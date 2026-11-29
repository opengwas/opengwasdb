"""Store validation: `validate_store` runs the Validation Rule registry (ADR 0074).

The rules live in `validation/rules/`, one module to a subject; their names, in
the order they run, are spec §20.0's. Beside the registry here are the rules that
stay with code of this module: the manifest, the Dense Component opening (both
through `_load_manifest`), and source fidelity, whose read is one function (#56).
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import closing
from pathlib import Path
from typing import NamedTuple

import numpy as np

from opengwasdb.encoding import (
    StoreCodec,
)
from opengwasdb.encoding.sd_units import PhenotypeSd
from opengwasdb.store.open import OpenGWASDBStore, open_store
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.associations import Cells, DenseGridReader
from opengwasdb.store_reader.associations import present as present_cells
from opengwasdb.store_reader.enums import PrimaryStorageLayout
from opengwasdb.store_reader.format import (
    UnsupportedFormatVersion,
    check_format_version,
    indels_reference_first,
)
from opengwasdb.store_reader.hybrid import dense_component_path
from opengwasdb.store_reader.manifest import StoreManifest
from opengwasdb.store_reader.top_hits import threshold_key
from opengwasdb.validation.fidelity_chain import ChainRefused, FidelityChain, fidelity_chain
from opengwasdb.validation.rule import (
    Check,
    Finding,
    Kind,
    Rule,
    Severity,
    Target,
    ValidationOptions,
    ValidationResult,
    check_registry,
)
from opengwasdb.validation.rules import analyses as analyses_rules
from opengwasdb.validation.rules import associations as association_rules
from opengwasdb.validation.rules import by_variant as by_variant_rules
from opengwasdb.validation.rules import clumps as clump_rules
from opengwasdb.validation.rules import completion as completion_rules
from opengwasdb.validation.rules import cpra_manifest, cpra_reference, cpra_rsid, cpra_table
from opengwasdb.validation.rules import csr as csr_rules
from opengwasdb.validation.rules import encoding as encoding_rules
from opengwasdb.validation.rules import hybrid as hybrid_rules
from opengwasdb.validation.rules import layout as layout_rules
from opengwasdb.validation.rules import release as release_rules
from opengwasdb.validation.rules import rho as rho_rules
from opengwasdb.validation.rules import sample_size as sample_size_rules
from opengwasdb.validation.rules import sequence as sequence_rules
from opengwasdb.validation.rules import side_tables as side_table_rules
from opengwasdb.validation.rules import subsets as subset_rules
from opengwasdb.validation.rules import top_hits as top_hit_rules
from opengwasdb.validation.rules import variants as variant_rules
from opengwasdb.validation.rules import z_plausibility as z_plausibility_rules
from opengwasdb.validation.rules.release import REQUIRED
from opengwasdb.validation.run import evaluate, selected
from opengwasdb.variants.legacy_table import open_legacy_variant_table
from opengwasdb.variants.normalise import canonical_alid


def validate_store(
    path: str | Path,
    source: str | Path | Sequence[str | Path] | None = None,
    *,
    fidelity_samples: int = 2000,
    fidelity_seed: int = 0,
    source_assembly: str | None = None,
    chain_file: str | Path | None = None,
    rules: Collection[str] | None = None,
    n_workers: int = 1,
    ld_stores: Mapping[str, str | Path] | None = None,
    ld_stores_y: Mapping[str, str | Path] | None = None,
    byte_genome: str | Path | None = None,
    dbsnp: str | Path | None = None,
) -> ValidationResult:
    """Validate a Store Release directory by running every Validation Rule that applies.

    Internal (structural) validation is always run.  When ``source`` is given —
    the original dataset the store was built from — a **source-fidelity** check
    is also run for dense stores: a random sample of source associations is
    compared against the store, joined through the stored source-ALID
    provenance (or, where the store has none, via liftover). A sample from
    another assembly is always lifted, through the build's own lift, to sign
    its z as a reverse-strand block made the build store it (#486).

    ``rules`` runs only the named rules and the rules they run after; a name no
    rule has is refused before anything is read.

    ``ld_stores`` maps an Assigned Ancestry to the LD Store its Analyses were clumped
    against; given, `clumps.reclump` re-clumps a seeded sample of them (ADR 0106).
    ``ld_stores_y`` maps an ancestry to its Y Store, which its Analyses' Y rows were
    clumped against (ADR 0109); the re-clump uses it too.

    ``n_workers`` spreads the bands of each Dense grid's association scan across
    that many forked workers (issue #315); the report is the one a single process
    makes. Every other check, and an association sequence's scan, runs here.

    ``byte_genome`` gives a 0.4.0 release's Byte Genome, which ``variant_table.ref_alt``
    and ``variant_table.indel_left_aligned`` read a seeded sample of its rows against
    (``fidelity_seed``, spec §20.0a); ``dbsnp`` gives the derived dbSNP table
    ``variant_table.rsid_dbsnp`` reads its rsids against. Each rule is recorded as not run
    without its input, and a release before 0.4.0 is judged by neither.
    """
    if rules is not None:
        selected(RULES, rules)
    if n_workers < 1:
        raise ValueError(f"n_workers must be at least 1, got {n_workers}")
    options = ValidationOptions(
        source, fidelity_samples, fidelity_seed, source_assembly, chain_file, n_workers,
        ld_stores, ld_stores_y, byte_genome, dbsnp,
    )
    errors: list[str] = []
    store = _load_manifest(Path(path), errors)
    if store is None:
        return ValidationResult(
            findings=tuple(Finding(MANIFEST_RULE, Severity.ERROR, e, ".") for e in errors)
        )
    return evaluate(RULES, release_targets(store, options), rules)


def release_targets(store: OpenGWASDBStore, options: ValidationOptions) -> list[Target]:
    """The targets one Store Release is judged as.

    A Dense release is a release and its grid; a Ragged one, a release and its
    association sequence. A Hybrid release is its outer release, its Ragged
    Overflow, and its Dense Component, which is a nested Store Release (spec §16)
    judged as one, by the same rules, when it opens as a Dense release; when it
    does not, the Hybrid rules say why and nothing is judged against it.
    """
    release = Target(Kind.RELEASE, ".", store, options=options)
    layout = store.manifest.primary_layout
    if layout is PrimaryStorageLayout.DENSE:
        return [release, Target(Kind.GRID, "data.zarr", store, parent=release, options=options)]
    sequence = Target(Kind.CSR, "data.zarr/ragged", store, parent=release, options=options)
    if layout is PrimaryStorageLayout.RAGGED:
        return [release, sequence]
    targets = [release, sequence]
    component = _load_manifest(dense_component_path(store.path), [])
    if component is not None and component.manifest.primary_layout is PrimaryStorageLayout.DENSE:
        nested = Target(Kind.RELEASE, "dense", component, parent=release, options=options)
        grid = Target(Kind.GRID, "dense/data.zarr", component, parent=nested, options=options)
        targets += [nested, grid]
    return targets


# --- the registry, and the rules that live beside it ---

#: The rule a release that cannot be opened fails: nothing else can be targeted.
MANIFEST_RULE = "manifest.loads"


def _not_dense(target: Target) -> bool:
    return target.layout is not PrimaryStorageLayout.DENSE


def _source_given(target: Target) -> bool:
    return target.options.source is not None


def _component_opens(target: Target) -> Iterator[str]:
    """A Hybrid release's Dense Component opens, as a Dense release (ADR 0026)."""
    errors: list[str] = []
    dense_store = _load_manifest(dense_component_path(target.store.path), errors)
    yield from errors
    if dense_store is not None and dense_store.manifest.primary_layout is not (
        PrimaryStorageLayout.DENSE
    ):
        yield (
            f"Dense Component manifest must be primary_layout=dense "
            f"(got {dense_store.manifest.primary_layout.value})"
        )


def _top_level_dense_grid(target: Target) -> bool:
    return target.layout is PrimaryStorageLayout.DENSE and not target.is_component


def _fidelity_unsupported(_target: Target) -> list[str]:
    return ["source-fidelity check is only supported for dense stores"]


def _source_fidelity(target: Target) -> list[str]:
    errors: list[str] = []
    options = target.options
    assert options.source is not None
    _validate_source_fidelity(
        target.store,
        options.source,
        errors,
        n_samples=options.fidelity_samples,
        seed=options.fidelity_seed,
        source_assembly=options.source_assembly,
        chain_file=options.chain_file,
    )
    return errors


def _after(rules: tuple[Rule, ...], anchor: str, new: tuple[Rule, ...]) -> tuple[Rule, ...]:
    """`rules` with `new` straight after the rule named `anchor`."""
    at = next(i for i, rule in enumerate(rules) if rule.name == anchor) + 1
    return (*rules[:at], *new, *rules[at:])


#: §20.0's release rules, and the manifest rules of a 0.4.0 release after the stamp's.
_RELEASE_RULES = _after(release_rules.RULES, "manifest.format_stamp", cpra_manifest.RULES)

#: The Variant Table rules: 0.3's, with a 0.4.0 release's in the place of each it does not
#: judge (spec §20.0a, `cpra_table.splice`).
_VARIANT_RULES = cpra_table.splice(
    variant_rules.RULES,
    {
        "variant_table.rsid_rows": (
            cpra_rsid.RULES[cpra_rsid.RSID_INTEGER_INDEX],
            cpra_rsid.RULES[cpra_rsid.RSID_ALIAS_INDEX],
        ),
        "variant_table.source_alid": (
            *cpra_reference.RULES,
            cpra_rsid.RULES["variant_table.rsid_dbsnp"],
        ),
    },
)

#: The rules before source fidelity, in order: it samples what a Store holds, so it
#: runs only on a release none of them found wrong.
_BEFORE_FIDELITY: tuple[Rule, ...] = (
    Check(name=MANIFEST_RULE, kinds=Kind.RELEASE, run=lambda _target: ()),
    *_RELEASE_RULES,
    *_VARIANT_RULES,
    *analyses_rules.TABLE_RULES,
    *csr_rules.RULES,
    *hybrid_rules.RULES,
    Check(
        name=hybrid_rules.COMPONENT,
        kinds=Kind.RELEASE,
        when=hybrid_rules.is_hybrid,
        after=(REQUIRED,),
        run=_component_opens,
    ),
    *hybrid_rules.COMPONENT_RULES,
    *encoding_rules.RULES,
    *sample_size_rules.CHECKS,
    *by_variant_rules.CHECKS,
    *association_rules.CHECKS,
    *completion_rules.CHECKS,
    *sequence_rules.RULES,
    by_variant_rules.COUNTS,
    sequence_rules.OVERFLOW_ASSOCIATED,
    *association_rules.PRESENCE_RULES,
    *completion_rules.RULES,
    *association_rules.EAF_RULES,
    *z_plausibility_rules.RULES,
    *side_table_rules.RULES,
    *sample_size_rules.RULES,
    *top_hit_rules.STRUCTURE_RULES,
    *top_hit_rules.VALUE_RULES,
    *clump_rules.RULES,
    by_variant_rules.SAMPLE,
    *completion_rules.METADATA_RULES,
    *rho_rules.RULES,
    *layout_rules.RULES,
    *subset_rules.RULES,
    *analyses_rules.ORIENTATION_RULES,
)

RULES: tuple[Rule, ...] = check_registry(
    [
        *_BEFORE_FIDELITY,
        Check(
            name="fidelity.unsupported",
            kinds=Kind.RELEASE,
            when=lambda target: _source_given(target) and _not_dense(target),
            run=_fidelity_unsupported,
        ),
        Check(
            name="fidelity.source",
            kinds=Kind.GRID,
            when=lambda target: _source_given(target) and _top_level_dense_grid(target),
            # Source fidelity has always run only on a release with no error, so only a
            # failed prerequisite stops it. A rule skipped for having nothing to judge,
            # such as a range check on a component holding no frequencies, is no error.
            after=tuple(r.name for r in _BEFORE_FIDELITY if r.severity is Severity.ERROR),
            only_failures_block=True,
            run=_source_fidelity,
        ),
    ]
)


def _open_to_judge(store_path: Path) -> OpenGWASDBStore:
    """TEMPORARY: `open_store`, except that it does not refuse a 0.4.0 release for what the manifest
    declares of its CPRA form (spec §2): the Store Reader refuses it at open, and a release
    refused there is reported by `manifest.loads` alone. `manifest.cpra_normal_form` and its
    three siblings judge those declarations, each fault by its own rule, so the validator
    reads the manifest and checks the format version as `open_release` does and leaves the
    declarations to them. A rule that then reads the Variant Axis of a release whose
    declaration is refused fails, naming it, as it would on a release that cannot be read.

    Until ogquery's `orch/525/517-validate-open` (`open_release(refuse_declarations=False)`)
    is merged and locked this retypes `open_release`'s two steps, and so leaves out the
    Hybrid equality check and `record_opened`; it then becomes `open_store(path,
    refuse_declarations=False)`."""
    manifest = StoreManifest.load(store_path)
    check_format_version(manifest.format_version, source=f"release at {store_path}")
    return OpenGWASDBStore(path=store_path, manifest=manifest, legacy=open_legacy_variant_table)


def _load_manifest(store_path: Path, errors: list[str]) -> OpenGWASDBStore | None:
    try:
        return _open_to_judge(store_path)
    except UnsupportedFormatVersion as exc:
        errors.append(str(exc))
    except KeyError as exc:
        errors.append(f"manifest missing required field: {exc.args[0]}")
    except ValueError as exc:
        errors.append(f"manifest has invalid enum value: {exc}")
    except FileNotFoundError:
        errors.append("missing manifest.json")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"manifest is malformed: {exc}")
    return None




# ── Source-fidelity check ────────────────────────────────────────────────────
# Confirm the store faithfully persisted the *values* of the original dataset —
# the one class of bug internal validation structurally cannot catch (a store
# that is self-consistent but systematically wrong: sign flip, allele
# orientation, z/se swap, wrong analysis column, liftover mis-map, quantisation
# corruption). We reuse the build's own readers, so this is a round-trip
# persistence check, not an independent oracle of the normalisation maths.

_FIDELITY_MAX_FILES = 25
_FIDELITY_SCAN_PER_FILE = 100_000
# A sampled cell is compared against the source value put through the store's
# own codec -- the same quantisation the store applied -- with a tolerance
# loose enough for that rounding but far tighter than any sign/scale/column bug.
_FIDELITY_RTOL = 1e-2
_FIDELITY_ATOL = 1e-2
# One source association in canonical form as the build readers yield it:
# (analysis_id, chrom, pos, a1, a2, z, se) -- and one sampled-and-matched store
# cell carrying its source z (signed on the Store's A1) and se, plus the source ALID
# for diagnostics.
_FidelitySample = tuple[str, str, int, str, str, float, float]
_FidelityCell = tuple[int, int, float, float, str]


def _normalise_assembly(name: str) -> str:
    n = str(name).strip().lower()
    if n in {"grch37", "hg19", "b37", "37"}:
        return "hg19"
    if n in {"grch38", "hg38", "b38", "38"}:
        return "hg38"
    return n


def _is_vcf_path(path: Path) -> bool:
    s = str(path).lower()
    return s.endswith((".vcf", ".vcf.gz", ".vcf.bgz", ".bcf"))


class _Unit(NamedTuple):
    """One source file: its Analysis (``None`` where nothing names it), whether it
    is a VCF, and the SD its manifest row declares (1 where it declares none)."""

    analysis_id: str | None
    path: Path
    is_vcf: bool
    se_divisor: float


def _source_units(
    source: str | Path | Sequence[str | Path], errors: list[str]
) -> list[_Unit]:
    """Resolve ``source`` into (analysis_id_or_None, path, is_vcf) units.

    A single TSV whose header carries an analysis id and a source file column is
    treated as a build manifest (one analysis per file); any other path is a
    source file that names no Analysis.
    """
    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.exists():
            errors.append(f"source path does not exist: {p}")
            return []
        try:
            manifest = _manifest_units(p)
        except ValueError as exc:
            errors.append(f"source-fidelity: {exc}")
            return []
        return manifest if manifest is not None else _unnamed_units([p], errors)
    return _unnamed_units([Path(item) for item in source], errors)


def _header_columns(path: Path) -> list[str]:
    """The tab-separated header of a plain-text file, or none if it is not one."""
    if _is_vcf_path(path) or str(path).lower().endswith(".gz"):
        return []
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.readline().rstrip("\r\n").split("\t")
    except (OSError, UnicodeDecodeError):
        return []


def _manifest_columns(path: Path) -> tuple[str, str] | None:
    """The (analysis id, source file) columns of a build manifest's header, or
    ``None`` if ``path`` is not one."""
    columns = _header_columns(path)
    id_column = next((c for c in ("analysis_id", "trait_id") if c in columns), None)
    file_column = next((c for c in ("source_file", "file_path") if c in columns), None)
    return None if id_column is None or file_column is None else (id_column, file_column)


def _manifest_units(path: Path) -> list[_Unit] | None:
    """The units of a build manifest, or ``None`` if ``path`` is not one.

    Each carries the SD its row declares, which the build divided the Analysis's
    standard errors by (#18), so the source is compared as the build stored it.
    """
    from opengwasdb.layouts.build_manifest import read_manifest

    if _manifest_columns(path) is None:
        return None
    return [
        _Unit(row.trait_id, Path(row.file_path), _is_vcf_path(Path(row.file_path)), row.se_divisor)
        for row in read_manifest(path)
    ]


def _unnamed_units(
    paths: Sequence[Path], errors: list[str]
) -> list[_Unit]:
    """Units for sources no manifest names. An association TSV holds one Analysis
    and does not say which, so it is refused rather than sampled under none."""
    for path in paths:
        if not _is_vcf_path(path):
            errors.append(
                f"source-fidelity: {path} is an association TSV, which names no Analysis; "
                "give the build manifest that lists it"
            )
    # No manifest declares an SD for these, so the comparison is against the
    # source as it stands: a Store that standardised it fails, rather than passes.
    return [_Unit(None, path, _is_vcf_path(path), 1.0) for path in paths]


def _stream_unit(
    unit: _Unit, *, reference_first: bool
) -> Iterator[tuple[str, str, int, str, str, float, float]]:
    """Yield canonical (analysis_id, chrom, pos, a1, a2, z, se) from one source.

    ``reference_first`` is whether the Store spells an indel's ALID reference
    first (`indels_reference_first`, ADR 0079). A Store before it sorts an
    indel's alleles, so a deletion is spelt, and its z signed, as that Store
    spells it: alleles sorted, z negated with them.
    """
    from opengwasdb.model.enums import StoredEffectScale
    from opengwasdb.readers.association_tsv import ASSOCIATION_TSV_CAPABILITY
    from opengwasdb.readers.gwas_vcf import GWAS_VCF_CAPABILITY
    from opengwasdb.readers.interface import StreamTally
    from opengwasdb.readers.registry import resolve_reader
    from opengwasdb.variants.normalise import alid_alleles, sorted_alid_alleles

    analysis_id, path, is_vcf, se_divisor = unit
    if analysis_id is None:
        return  # a source that names no Analysis has been refused by `_source_units`
    # The scale is never read: this check compares stored z/se against the
    # source, and neither the scale nor the EAF plays a part in that.
    capability = GWAS_VCF_CAPABILITY if is_vcf else ASSOCIATION_TSV_CAPABILITY
    reader = resolve_reader(capability, path, StoredEffectScale.SD)
    standardised = PhenotypeSd.dividing_by(se_divisor)
    # Read as the build reads it: a row it dropped as malformed is not a failure.
    for association in reader.stream_associations(StreamTally()):
        a1, a2 = alid_alleles(association.ref, association.alt)
        z = association.z
        if not reference_first and sorted_alid_alleles(a1, a2) != (a1, a2):
            a1, a2, z = a2, a1, -z
        se = association.se
        if se_divisor != 1.0:
            # The build's own standardisation (ADR 0084): the SE it stored, to the bit.
            se = float(standardised.standardised(np.array([se], dtype=np.float32), 0, 1)[0])
        yield (analysis_id, association.chromosome, association.position, a1, a2, z, se)


def _sample_sources(
    units: list[_Unit], n_samples: int, rng: np.random.Generator, *, reference_first: bool
) -> list[tuple[str, str, int, str, str, float, float]]:
    """Reservoir-sample up to ``n_samples`` associations across a random subset
    of source files (scan-capped per file so cost stays bounded)."""
    if not units:
        return []
    order = rng.permutation(len(units))[:_FIDELITY_MAX_FILES]
    reservoir: list[tuple[str, str, int, str, str, float, float]] = []
    seen = 0
    for u in order:
        scanned = 0
        for item in _stream_unit(units[int(u)], reference_first=reference_first):
            seen += 1
            scanned += 1
            if len(reservoir) < n_samples:
                reservoir.append(item)
            else:
                j = int(rng.integers(0, seen))
                if j < n_samples:
                    reservoir[j] = item
            if scanned >= _FIDELITY_SCAN_PER_FILE:
                break
    return reservoir


def _resolve_via_origin(store_path: Path, wanted: set[str]) -> dict[str, int] | None:
    """Map wanted source ALIDs → variant_index via the stored source_alid column
    in one streamed pass. Returns None if the store predates that column."""
    with closing(open_store(store_path).variant_axis(aliases=False)) as axis:
        return axis.indices_by_source_alid(wanted)


def _draw_fidelity_samples(
    source: str | Path | Sequence[str | Path],
    errors: list[str],
    *,
    n_samples: int,
    seed: int,
    reference_first: bool,
) -> list[_FidelitySample] | None:
    """Sampling phase: deterministically reservoir-sample source associations.

    ``source`` is resolved into per-file units, then up to ``n_samples``
    associations are drawn with a generator seeded by ``seed``, so repeated
    validation of the same store reproduces the same sample. Returns None --
    having already recorded why in ``errors`` -- when the source is unusable
    (missing path) or no associations could be read from it.
    """
    units = _source_units(source, errors)
    if not units and not errors:
        errors.append("source-fidelity: the source names no Analysis to check the store against")
    if errors or not units:
        return None
    samples = _sample_sources(
        units, n_samples, np.random.default_rng(seed), reference_first=reference_first
    )
    if not samples:
        errors.append("source-fidelity: no associations could be read from the source")
        return None
    return samples


def _lookup_variant_rows(store_path: Path, alid_to_identifier: dict[str, str]) -> dict[str, int]:
    """Resolve source ALIDs → variant_index through the Variant Index.

    ``alid_to_identifier`` maps each source ALID to the identifier to look up --
    its own canonical ALID for a same-assembly join, the lifted HG38 ALID for a
    cross-assembly one.
    """
    row_by_alid: dict[str, int] = {}
    va = open_store(store_path).variant_axis(aliases=False)
    try:
        for src_alid, identifier in alid_to_identifier.items():
            rec = va.by_identifier(identifier)
            if rec is not None:
                row_by_alid[src_alid] = rec.variant_index
    finally:
        va.close()
    return row_by_alid


class _ResolvedRows(NamedTuple):
    """Each sampled source ALID's store row, and the sampled ALIDs a reverse-strand
    lift re-oriented: the Store holds their source z negated (#284, #486)."""

    row_by_alid: dict[str, int]
    reoriented: frozenset[str]


class _Lift(NamedTuple):
    """A cross-assembly check's lift: from the source's assembly to the Store's,
    through the chain the build lifted with (`fidelity_chain`)."""

    src_asm: str
    store_asm: str
    chain: FidelityChain


class _LiftedSample(NamedTuple):
    """Where the lift puts one sample: its ALID on the Store's assembly, and whether
    the lift re-oriented it (`statistics_swap`)."""

    alid: str
    reoriented: bool


def _sample_alid(sample: _FidelitySample) -> str:
    """A sample's source ALID: its alleles are already A1 first."""
    _aid, chrom, pos, a1, a2, _z, _se = sample
    return canonical_alid(chrom, pos, a1, a2)


def _lift_samples(samples: list[_FidelitySample], lift: _Lift) -> dict[str, _LiftedSample]:
    """Each lifted sample's source ALID -> where the lift puts it, by the build's own
    lift and rule (`lifted_rows`, `statistics_swap`), so the validator holds no strand
    rule of its own.

    A sample is keyed by its A1 first, and its z is signed on A1, so
    `statistics_swap` answers exactly whether that z is the Store's negated: the
    build asks the same of the source's own allele order, about the same A1.
    A sample the chain places nowhere is absent.
    """
    from opengwasdb.build.liftover import lifted_rows, statistics_swap

    keys = {(c, p, a1, a2) for (_a, c, p, a1, a2, _z, _s) in samples}
    lifted, _attempts, _failures = lifted_rows(
        keys, from_build=lift.src_asm, to_build=lift.store_asm, chain_file=lift.chain.path
    )
    return {
        canonical_alid(*key): _LiftedSample(row.alid, statistics_swap(key, row))
        for key, row in lifted.items()
    }


def _resolve_fidelity_rows(
    store_path: Path,
    samples: list[_FidelitySample],
    errors: list[str],
    lift: _Lift | None,
) -> _ResolvedRows:
    """Row-resolution phase: map each sampled source variant to a store row.

    Assembly-dependent: same-assembly samples (``lift`` None) join through the
    canonical ALID; cross-assembly ones are lifted (`_resolve_lifted_rows`).
    """
    if lift is not None:
        return _resolve_lifted_rows(store_path, samples, errors, lift)
    same = _lookup_variant_rows(store_path, {a: a for a in map(_sample_alid, samples)})
    return _ResolvedRows(same, frozenset())


def _resolve_lifted_rows(
    store_path: Path, samples: list[_FidelitySample], errors: list[str], lift: _Lift
) -> _ResolvedRows:
    """Cross-assembly row resolution. The samples are lifted, always, because only
    the chain says which of them a reverse-strand block re-oriented -- a
    palindromic pair's ALID reads the same on either strand (#486). Their rows come
    from the stored `source_alid` column, or from the lifted ALID where the store
    has none (`_held_where_placed`).
    """
    lifted = _lift_samples(samples, lift)
    reoriented = frozenset(alid for alid, placed in lifted.items() if placed.reoriented)
    by_lift = _lookup_variant_rows(store_path, {a: placed.alid for a, placed in lifted.items()})
    origin_map = _resolve_via_origin(store_path, set(map(_sample_alid, samples)))
    if origin_map is None:
        return _ResolvedRows(by_lift, reoriented)  # the store records no source_alid
    return _ResolvedRows(
        _held_where_placed(origin_map, by_lift, errors, lift.chain), reoriented
    )


def _held_where_placed(
    origin_map: dict[str, int],
    by_lift: dict[str, int],
    errors: list[str],
    chain: FidelityChain,
) -> dict[str, int]:
    """The rows the Store holds by `source_alid` that the chain places on the same row.

    Any other -- placed nowhere, or on another row -- cannot be oriented, so it is
    reported, naming the chain, rather than compared under a guessed strand or
    dropped unsaid.
    """
    unplaced = sorted(a for a, row in origin_map.items() if by_lift.get(a) != row)
    if unplaced:
        errors.append(
            f"source-fidelity: {chain.name} does not place {len(unplaced)} sampled source "
            f"association(s) on the row the Store holds by source_alid (e.g. {unplaced[0]}), "
            f"so their strand is unknown -- give the chain the build lifted with"
        )
    skip = set(unplaced)
    return {a: row for a, row in origin_map.items() if a not in skip}


def _match_fidelity_pairs(
    store_path: Path,
    samples: list[_FidelitySample],
    resolved: _ResolvedRows,
    errors: list[str],
) -> list[_FidelityCell] | None:
    """Analysis-matching phase: join each sample onto a (row, column) cell, its
    z signed as the Store signs it (`swap_one`, on a row a lift re-oriented).

    A sample whose Analysis the store does not hold, or whose variant row it
    does not carry, is counted rather than silently dropped; when nothing
    matches, one diagnostic names both counts so a wrong source and a wrong
    assembly stay distinguishable. Returns None after recording that error.
    """
    from opengwasdb.readers.orientation import swap_one

    col_by_aid = {
        row["analysis_id"]: int(row["analysis_index"])
        for row in read_analyses(store_path / "analyses.tsv").rows
    }
    pairs: list[_FidelityCell] = []
    n_unmatched_variant = 0
    n_unmatched_analysis = 0
    for sample in samples:
        aid, _c, _p, _a1, _a2, z, se = sample
        col = col_by_aid.get(aid)
        if col is None:
            n_unmatched_analysis += 1
            continue
        alid = _sample_alid(sample)
        row = resolved.row_by_alid.get(alid)
        if row is None:
            n_unmatched_variant += 1
            continue
        stored_z, _eaf = swap_one(alid in resolved.reoriented, z, None)
        pairs.append((row, col, stored_z, se, alid))
    if not pairs:
        errors.append(
            f"source-fidelity: none of {len(samples)} sampled source associations could be "
            f"matched to a store cell ({n_unmatched_variant} variants, {n_unmatched_analysis} "
            f"analyses unmatched) — check source_assembly / that this is the right source"
        )
        return None
    return pairs


def _fidelity_blocks(
    store: OpenGWASDBStore, pairs: list[_FidelityCell]
) -> tuple[np.ndarray, np.ndarray, dict[int, int], dict[int, int]]:
    """Read the matched cells' z/se as one bounded block plus index maps.

    Returns ``(z_block, se_block, row_index, col_index)`` where the index maps
    take each pair's variant/analysis index to its position in the block.
    """
    urows = sorted({pr[0] for pr in pairs})
    ucols = sorted({pr[1] for pr in pairs})
    ri = {r: i for i, r in enumerate(urows)}
    ci = {c: i for i, c in enumerate(ucols)}
    grid = DenseGridReader.open(
        store.arrays(mode="r"), store.manifest.encoding, source=f"Dense Store Release {store.path}"
    )
    # A cross region comes Analysis-major: one run of the rows per column.
    found = grid.inspect(Cells.cross(urows, ucols), expect_spaces=grid.spaces)
    shape = (len(ucols), len(urows))
    return found.z.reshape(shape).T, found.se.reshape(shape).T, ri, ci


def _compare_fidelity_cells(
    store: OpenGWASDBStore, pairs: list[_FidelityCell]
) -> tuple[int, list[str]]:
    """Comparison phase: compare each matched cell against its source value.

    The reference is what the store's plan promises to hold. `z` is quantised by
    the store's own codec. Under a residual `se` plan it is the source's own
    `float32`: an exact exception is that value, and an ordinary cell is within
    the coding's tolerance of it (spec §6a). Under a `float16` plan it is the
    codec's rounding of the source, because, before 0.2.3, an SE of 65,520 or more is `+inf`
    there (spec §15). A cell whose store value is missing is skipped, not
    compared: a store holding *no* finite value at any matched cell is a
    different failure (dropped associations), reported by the caller.
    """
    z_blk, se_blk, ri, ci = _fidelity_blocks(store, pairs)
    codec = StoreCodec(store.manifest.encoding)

    n_compared = 0
    mismatches: list[str] = []
    for row, col, z_src, se_src, alid in pairs:
        sz = z_blk[ri[row], ci[col]]
        sse = se_blk[ri[row], ci[col]]
        if not present_cells(np.array([sz]), np.array([sse]))[0]:
            continue
        n_compared += 1
        z_ref = float(codec.quantise_z(np.array([z_src]))[0])
        se_ref = (
            float(np.float32(se_src))
            if codec.encoding.se.is_residual
            else float(codec.float16_se(np.array([se_src]))[0])
        )
        if not (
            np.isclose(sz, z_ref, rtol=_FIDELITY_RTOL, atol=_FIDELITY_ATOL)
            and np.isclose(sse, se_ref, rtol=_FIDELITY_RTOL, atol=_FIDELITY_ATOL)
        ):
            if len(mismatches) < 5:
                mismatches.append(
                    f"{alid}: store z={sz:.4f} se={sse:.4f} vs source "
                    f"z={z_src:.4f} (on the stored A1) se={se_src:.4f}"
                )
    return n_compared, mismatches


def _report_fidelity_disagreements(
    errors: list[str], pairs: list[_FidelityCell], n_compared: int, mismatches: list[str]
) -> None:
    """Reporting phase: turn the comparison outcome into a hard error.

    Disagreements name the store/source pair; matched cells where the store
    holds no finite value at all are reported as possible dropped associations.
    """
    if mismatches:
        errors.append(
            f"source-fidelity: {len(mismatches)}{'+' if len(mismatches) == 5 else ''} of "
            f"{n_compared} compared associations disagree with the source (e.g. {mismatches[0]})"
        )
    elif n_compared == 0:
        errors.append(
            f"source-fidelity: matched {len(pairs)} source associations but the store held no "
            f"finite value at any of those cells (possible dropped associations)"
        )


def _fidelity_lift(
    store: OpenGWASDBStore, source_assembly: str | None, chain_file: str | Path | None
) -> _Lift | None:
    """The lift a check of ``store`` needs: None for a source on the Store's own
    assembly; otherwise through the chain the build lifted with (`fidelity_chain`,
    which raises `ChainRefused` where it cannot be known)."""
    store_asm = _normalise_assembly(store.manifest.reference_assembly)
    src_asm = _normalise_assembly(source_assembly) if source_assembly else store_asm
    if src_asm == store_asm:
        return None
    return _Lift(src_asm, store_asm, fidelity_chain(store.manifest.provenance, chain_file))


def _validate_source_fidelity(
    store: OpenGWASDBStore,
    source: str | Path | Sequence[str | Path],
    errors: list[str],
    *,
    n_samples: int,
    seed: int,
    source_assembly: str | None,
    chain_file: str | Path | None,
) -> None:
    """Cross-check the source's z/se against the store (issue #130).

    A thin orchestrator over five phases -- deterministic sampling, row
    resolution (assembly-dependent), Analysis matching, block comparison, and
    mismatch reporting -- each of which guards the read in front of it.
    """
    try:
        lift = _fidelity_lift(store, source_assembly, chain_file)
    except ChainRefused as refused:
        errors.append(f"source-fidelity: {refused}")
        return
    samples = _draw_fidelity_samples(
        source,
        errors,
        n_samples=n_samples,
        seed=seed,
        reference_first=indels_reference_first(store.manifest.format_version),
    )
    if samples is None:
        return
    resolved = _resolve_fidelity_rows(store.path, samples, errors, lift)
    pairs = _match_fidelity_pairs(store.path, samples, resolved, errors)
    if pairs is None:
        return
    n_compared, mismatches = _compare_fidelity_cells(store, pairs)
    _report_fidelity_disagreements(errors, pairs, n_compared, mismatches)

def default_top_hit_key(threshold: float = 5e-8) -> str:
    return threshold_key(threshold)
