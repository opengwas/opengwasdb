"""The build's passes over the genotypes, between `opengwasdb.ld.build.build` and the modules it
uses.

1. `plan`: the samples, the filesets and the PC File, each refused if unusable.
2. `opengwasdb.ld.build.variant_set`: every record, once; the Variant Set and the PC Check's
windows.
3. `choose`: the PC Check, and the covariates it keeps (k > 0).
4. `drop_flat`: the variants with no variance left after PC Adjustment, dropped and counted
   (build-inputs §6, filter 4). It needs the covariates, which need every chromosome's windows,
   and the Variant Set must be final before the store's variant table is written, so at k > 0
   it is a pass of its own.
5. `write_ld`: each chromosome's r, tile by tile, through `StoreWriter`, which makes the store of
   it (ogld#17).
"""

from __future__ import annotations

from collections.abc import Generator, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
from ogquery.ld.format import InputError
from ogquery.ld.format.geometry import chromosome_index, local_rows, windows
from ogquery.ld.store import CpraVariants, Variants

from opengwasdb.ld.build import alleles, pc_check, record, tiles
from opengwasdb.ld.build.borrowed import Borrowed
from opengwasdb.ld.build.diagnostic import (
    CHANGE_BP,
    ChanceRates,
    ChangeHistogram,
    chance_rate,
    draw_pairs,
    draw_variants,
    outside_regions,
)
from opengwasdb.ld.build.inputs import (
    CHUNK_RECORDS,
    Fileset,
    PcFile,
    Samples,
    fileset,
    psam_iids,
    read_keep,
    read_pc_file,
)
from opengwasdb.ld.build.variant_set import Chromosome, CpraIdentity, Pass
from opengwasdb.ld.format import PcCheckFrom
from opengwasdb.ld.format.geometry import chromosome_ranges
from opengwasdb.ld.genotypes import Covariates, Genotypes, covariates, prepare, r, residuals
from opengwasdb.ld.genotypes.mask import SampleMask, masked_covariates
from opengwasdb.ld.genotypes.pvar import chromosome_of, pvar_chromosomes
from opengwasdb.ld.store import StoreWriter
from opengwasdb.variants.ploidy import OWN_STORE

STRINGS: Final = np.dtypes.StringDType()


@dataclass(frozen=True)
class Plan:
    """What a build reads: the panel's name, its samples, its filesets and its PC File."""

    panel: str
    samples: Samples
    filesets: list[Fileset]
    pcs: PcFile | None
    #: The kept samples' sex, from the psams' SEX column: X outside the PARs, and Y, need it.
    sexes: alleles.Sexes
    #: Each fileset's sample mask, in `filesets`' order: the samples of the axis it is read for
    #: (#538, ADR 0113). Every kept sample but for a Y or MT fileset converted for fewer.
    masks: list[SampleMask]

    def masked_pgens(self) -> list[str]:
        """The pgens read for fewer than every kept sample, by name: none for an LD Store, which
        has one sample axis and one n."""
        n = self.samples.n
        return [f.pgen.name for f, m in zip(self.filesets, self.masks, strict=True)
                if not m.covers(n)]

    def sexes_of(self, index: int) -> alleles.Sexes:
        """The sexes of fileset `index`'s mask, in the sample order."""
        return self.sexes.subset(self.masks[index].samples)


def plan(pgens: tuple[Path, ...], keep: Path, pcs: Path | None, panel: str) -> Plan:
    """The build's inputs, read and checked; `pcs` is None when no PC File is read (k = 0).

    The sample axis is the keep file's samples, in the order of the first fileset that holds
    them all; a Y or MT fileset converted for fewer (its conversion's Effective Keep) is read for
    those alone, its sample mask (#538, ADR 0113)."""
    kept = read_keep(keep, panel)
    wanted = [_converted_for(p, kept, panel) for p in pgens]
    sets, masks, order = _masked_filesets(pgens, wanted, kept, panel)
    names = [s.pgen.name for s in sets]
    if len(set(names)) != len(names):
        raise InputError(f"panel {panel}: two pgens share a file name: {', '.join(names)}")
    samples = Samples(tuple(order))
    sexes = alleles.sexes([s.psam for s in sets], samples.iids, panel)
    pc_file = None if pcs is None else read_pc_file(pcs, samples, panel)
    return Plan(panel, samples, sets, pc_file, sexes, masks)


def require_fileset_chromosomes(the_plan: Plan) -> None:
    """Every fileset judged by every chromosome its pvar names, before a call is decoded (#538,
    ADR 0113 decision 3), so no refusal waits on the filters or the variant pass:

    - a fileset read for fewer than every kept sample holds Y or MT alone: the autosomes, whose
      windows choose the PCs, and X are read from the whole sample axis, and a partial fileset
      whose every variant the filters would drop is refused all the same, never left out of the
      Store in silence;
    - a fileset holding Y is read for males alone by the psams' SEX (`alleles.require_males`),
      masked or not."""
    n = the_plan.samples.n
    for index, (read, mask) in enumerate(zip(the_plan.filesets, the_plan.masks, strict=True)):
        names = [chromosome_of(label, first, the_plan.panel)
                 for label, first in pvar_chromosomes(read.pvar, the_plan.panel)]
        if not mask.covers(n):
            _require_haploid_only(the_plan, index, names)
        if "Y" in names:
            keep = ("the keep file" if mask.covers(n) else
                    f"{read.pgen.name}'s Effective Keep, {read.pgen.stem}.keep,")
            alleles.require_males(the_plan.sexes_of(index), the_plan.panel, keep)


def _require_haploid_only(the_plan: Plan, index: int, names: list[str]) -> None:
    """Masked fileset `index`, holding chromosomes `names`, holds Y or MT alone."""
    others = [name for name in names if name not in record.CONVERTED]
    if others:
        read, mask = the_plan.filesets[index], the_plan.masks[index]
        raise InputError(
            f"panel {the_plan.panel}: {read.pgen.name} is read for {mask.n} of the "
            f"{the_plan.samples.n} kept samples and holds chromosome {', '.join(others)}; only Y "
            "and MT are read from a mask of the sample axis (#538, ADR 0113)"
        )


def _masked_filesets(
    pgens: tuple[Path, ...], wanted: list[list[str] | None], kept: list[str], panel: str
) -> tuple[list[Fileset], list[SampleMask], list[str]]:
    """Each pgen's fileset and sample mask, and the sample axis (`_axis`)."""
    whole, first = _axis(pgens, wanted, kept, panel)
    iids = psam_iids(first.psam, panel)
    order = [iids[i] for i in first.subset]
    sets, masks = [], []
    for index, pgen in enumerate(pgens):
        mine, mask = _mask_of(order, wanted[index])
        sets.append(first if index == whole else fileset(pgen, mine, mine, panel))
        masks.append(mask)
    return sets, masks, order


def _axis(
    pgens: tuple[Path, ...], wanted: list[list[str] | None], kept: list[str], panel: str
) -> tuple[int, Fileset]:
    """The first fileset `wanted` reads for every kept sample (None), whose order is the sample
    axis's, and its index; a build with none is refused."""
    whole = next((i for i, w in enumerate(wanted) if w is None), None)
    if whole is None:
        raise InputError(
            f"panel {panel}: every fileset was converted for fewer samples than the keep file "
            "lists, so none sets the sample axis; build a Y or MT fileset alone with its "
            "Effective Keep, or with a fileset of every kept sample (#538)"
        )
    return whole, fileset(pgens[whole], kept, None, panel)


def _mask_of(order: list[str], wanted: list[str] | None) -> tuple[list[str], SampleMask]:
    """The samples of the axis `order` a fileset is read for, in its order (all of them when
    `wanted` is None), and their mask."""
    held = set(order) if wanted is None else set(wanted)
    mine = [iid for iid in order if iid in held]
    at = {iid: i for i, iid in enumerate(order)}
    positions = np.array([at[iid] for iid in mine], dtype=np.int64)
    return mine, SampleMask(positions, Samples(tuple(mine)).sha256())


def _converted_for(pgen: Path, kept: list[str], panel: str) -> list[str] | None:
    """The samples a fileset is read for when its conversion kept fewer than the keep file
    lists: its effective keep, `<stem>.keep` beside it (`haploid.convert`), which must hold the
    samples its record hashes and only kept ones. None for a fileset read for every kept sample:
    one with no conversion record, or one converted for exactly the keep file's samples."""
    made = record.conversion_of(pgen, panel)
    if made is None or made["samples_sha256"] == Samples(tuple(kept)).sha256():
        return None
    effective = pgen.with_suffix(".keep")
    if not effective.is_file():
        raise InputError(
            f"panel {panel}: {pgen.name} was converted for {made.get('samples')} samples that are "
            f"not the build's; build it with its effective keep, {pgen.stem}.keep (ADR 0109), "
            "or beside a fileset of every kept sample with that keep beside it (#538)"
        )
    mine = read_keep(effective, panel)
    if Samples(tuple(mine)).sha256() != made["samples_sha256"]:
        raise InputError(
            f"panel {panel}: {effective.name} is not the samples "
            f"{record.conversion_record(pgen).name} records its conversion kept (their SHA-256 "
            "differs)"
        )
    outside = sorted(set(mine) - set(kept))
    if outside:
        raise InputError(
            f"panel {panel}: {effective.name} keeps {len(outside)} sample(s) the keep file does "
            f"not, such as {', '.join(outside[:3])}: a fileset is read only for kept samples"
        )
    return mine


@dataclass(frozen=True)
class Choice:
    """The covariates PC Adjustment regresses out, and the PC Check that chose them; `origin`
    names the Store that ran that check when it was borrowed (ADR 0109, D5)."""

    covariates: Covariates
    checked: pc_check.Checked | None
    origin: PcCheckFrom | None = None


def choose(the_plan: Plan, found: Pass, k_target: int, k_min: int) -> Choice:
    """The PC Check over every chromosome's windows, and the first up to `k_target` kept PCs."""
    n = the_plan.samples.n
    if the_plan.pcs is None:
        return Choice(covariates([], None, n), None)
    # PCs stay autosomal (ADR 0109, D5): only the autosomes were scanned.
    windows = pc_check.merge(
        [found.windows[c.name] for c in found.chromosomes if c.name in found.windows]
    )
    try:
        checked = pc_check.check(
            windows, the_plan.pcs.values, names=the_plan.pcs.names, k_target=k_target, k_min=k_min
        )
    except InputError as refused:
        raise InputError(f"panel {the_plan.panel}: {refused}") from refused
    columns = [the_plan.pcs.names.index(name) for name in checked.covariates]
    return Choice(covariates(checked.covariates, the_plan.pcs.values[:, columns], n), checked)


#: The Variant Sets a borrowed PC Check is for: each chromosome with a Store of its own, alone (Y
#: alone, MT alone), by the owner's ruling of 29 November 2026 (ADR 0109, D5).
_BORROWERS: Final = tuple([name] for name in OWN_STORE)


def lend(the_plan: Plan, found: Pass, borrowed: Borrowed, k_target: int, k_min: int) -> Choice:
    """The borrowed check's covariates, for a Variant Set of Y alone or MT alone; any other build,
    X alone included, is refused one, naming what it holds (ADR 0109, D5). The covariates are read
    from this build's PC File, which `borrow` matched by SHA-256."""
    held = [c.name for c in found.chromosomes]
    if held not in _BORROWERS:
        raise InputError(
            f"panel {the_plan.panel}: the build holds {', '.join(held)}; a PC Check is borrowed "
            "only by a Store of Y alone or MT alone, which has no autosomal window: any other "
            "runs its own (ADR 0109, D5)"
        )
    assert the_plan.pcs is not None, "BuildInputs refuses a borrowed check at k = 0"
    names = borrowed.covariates
    columns = [the_plan.pcs.names.index(name) for name in names]
    checked = pc_check.Checked(borrowed.check, names, borrowed.kept, k_target, k_min)
    values = the_plan.pcs.values[:, columns]
    return Choice(covariates(names, values, the_plan.samples.n), checked, borrowed.origin)


def _blocks(
    the_plan: Plan, chromosome: Chromosome, rows: int = CHUNK_RECORDS
) -> Iterator[tuple[int, npt.NDArray[np.float64]]]:
    """A chromosome's genotypes in Variant Set order, `rows` at a time: (first row, dosages)."""
    with Genotypes(the_plan.filesets[chromosome.fileset]) as genotypes:
        for first, stop in windows(0, len(chromosome), rows):
            yield first, genotypes.rows(chromosome.rows[first:stop])


def fileset_covariates(the_plan: Plan, chosen: Covariates) -> list[Covariates]:
    """`chosen`'s covariates over each fileset's mask, in `filesets`' order: `chosen` itself for
    a fileset of every kept sample, and the same PCs restricted to the mask's samples for one of
    fewer (`mask.masked_covariates`; the PCs stay autosomal, ADR 0109 D5). A restricted basis
    that is not of full rank refuses the build, naming the fileset, its mask and the PCs."""
    values = None
    if chosen.k:
        assert the_plan.pcs is not None, "covariates beyond the intercept come from the PC File"
        columns = [the_plan.pcs.names.index(name) for name in chosen.names]
        values = the_plan.pcs.values[:, columns]
    n = the_plan.samples.n
    out = []
    for read, mask in zip(the_plan.filesets, the_plan.masks, strict=True):
        try:
            out.append(masked_covariates(chosen, mask, n, values))
        except ValueError as refused:
            raise InputError(
                f"panel {the_plan.panel}: {read.pgen.name} is read for its sample mask, its "
                f"Effective Keep {read.pgen.stem}.keep, and {refused}; the PCs the PC Check chose "
                "are regressed out of every chromosome, so the build is refused rather than any "
                "of them dropped (ADR 0113, decision 4)"
            ) from refused
    return out


def drop_flat(the_plan: Plan, found: Pass, chosen: Covariates) -> list[Chromosome]:
    """The Variant Set without the variants PC Adjustment leaves no variance in, counted as
    `zero_variance` (build-inputs §6, filter 4). Each chromosome is adjusted over its mask."""
    if not chosen.k:
        return found.chromosomes
    by_fileset = fileset_covariates(the_plan, chosen)
    kept = []
    for chromosome in found.chromosomes:
        flat = np.zeros(len(chromosome), dtype=np.bool_)
        mine = by_fileset[chromosome.fileset]
        for first, dosages in _blocks(the_plan, chromosome):
            flat[first : first + len(dosages)] = residuals(dosages, mine)[1]
        found.dropped["zero_variance"] += int(flat.sum())
        if not flat.all():
            kept.append(chromosome.without(flat))
    if not kept:
        raise InputError(f"panel {the_plan.panel}: no variant has variance after PC Adjustment")
    return kept


def variants_table(chromosomes: list[Chromosome]) -> Variants:
    """Deprecated, and refused: a build no longer forms a sorted variant table (LD Store 0.2.0).
    It keys every variant by CPRA, r for ALT (LD Store 0.3.0; #462, ADR 0111), and its table is
    `cpra_variants_table`'s. Kept so a caller of the old name fails loudly, never reading a CPRA
    table as a sorted one."""
    raise TypeError(
        "passes.variants_table formed a sorted (LD Store 0.2.0) variant table, which no build "
        "writes since #462; call passes.cpra_variants_table, which returns CpraVariants"
    )


def cpra_variants_table(chromosomes: list[Chromosome]) -> CpraVariants:
    """The store's variant table (ld-store §2): the chromosomes in order, strings of any length."""
    oriented = [o for c in chromosomes for o in c.oriented]
    return CpraVariants(
        chrom=_strings(oriented, "chrom"),
        position=np.concatenate([c.position for c in chromosomes]),
        cpra=_strings(oriented, "cpra"),
        ref=_strings(oriented, "ref"),
        alt=_strings(oriented, "alt"),
        alt_frequency=np.concatenate([c.alt_frequency for c in chromosomes]),
    )


def _strings(oriented: list[CpraIdentity], name: str) -> npt.NDArray[np.str_]:
    """One identity column as numpy's variable-width strings: a fixed-width array would give
    every one of millions of ALIDs the width of the longest, an indel of up to 1,000 bases."""
    column: npt.NDArray[np.str_] = np.array([getattr(o, name) for o in oriented], dtype=STRINGS)
    return column


def _labels(chromosomes: list[Chromosome]) -> npt.NDArray[np.str_]:
    """The chromosome of each row of the Variant Set, in its order."""
    return np.concatenate([np.full(len(c), c.name) for c in chromosomes])


def chance(the_plan: Plan, chromosomes: list[Chromosome], chosen: Covariates) -> ChanceRates:
    """#405's chance-LD rates over the Variant Set (`opengwasdb.ld.build.diagnostic`)."""
    labels = _labels(chromosomes)
    if len(set(labels.tolist())) < 2:
        return ChanceRates(0, None, None)
    used = draw_variants(len(labels))
    first, second = draw_pairs(labels[used])
    calls, signs = _chance_calls(the_plan, chromosomes, used)
    rates = []
    for cov in (covariates([], None, the_plan.samples.n), chosen):
        block = prepare(calls, cov, signs)
        rates.append(chance_rate(r(block, block)[first, second]))
    return ChanceRates(len(first), rates[0], rates[1])


def _chance_calls(
    the_plan: Plan, chromosomes: list[Chromosome], rows: npt.NDArray[np.int64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    ranges = list(chromosome_ranges(_labels(chromosomes)).values())
    stops = [stop for _, stop in ranges]
    calls: list[npt.NDArray[np.float64]] = []
    signs: list[npt.NDArray[np.bool_]] = []
    for i, c in enumerate(chromosomes):
        own = chromosome_index(stops, rows) == i
        mine = local_rows(rows[own], ranges[i][0])
        picked = c.without(~np.isin(np.arange(len(c)), mine))
        calls.extend(dosages for _, dosages in _blocks(the_plan, picked))
        signs.append(picked.alt_sign)
    return np.concatenate(calls), np.concatenate(signs)


def write_ld(
    writer: StoreWriter,
    the_plan: Plan,
    chromosomes: list[Chromosome],
    chosen: Covariates,
    threads: int,
) -> ChangeHistogram:
    """Each chromosome's r, tile by tile, through `writer`, which makes the store of it (ld-store
    §3, §4, §5); return the change in r PC Adjustment made, for the PC Diagnostic (§7)."""
    change = ChangeHistogram()
    ranges = chromosome_ranges(_labels(chromosomes))
    for chromosome in chromosomes:
        inputs = tiles.Inputs(
            tiles.Band.of(chromosome.position, writer.far_bp, CHANGE_BP),
            outside_regions(chromosome.name, chromosome.position),
            ranges[chromosome.name][0],
            writer.cut,
        )
        units = _genotype_blocks(the_plan, chromosome, chosen)
        try:
            for cut, changed in tiles.tiles(inputs, units, threads):
                writer.write(cut)
                change.add(changed)
        finally:
            units.close()
    return change


def _genotype_blocks(
    the_plan: Plan, chromosome: Chromosome, chosen: Covariates
) -> Generator[tiles.GenotypeBlock, None, None]:
    """Prepared genotypes, a block at a time, in Variant Set order: after PC
    Adjustment by `chosen`, and at k > 0 also unadjusted, for the PC Diagnostic."""
    plain = covariates([], None, the_plan.samples.n) if chosen.k else None
    for first, dosages in _blocks(the_plan, chromosome, tiles.BLOCK_ROWS):
        alt_sign = chromosome.alt_sign[first : first + len(dosages)]
        adjusted = prepare(dosages, chosen, alt_sign)
        unadjusted = None if plain is None else prepare(dosages, plain, alt_sign)
        yield first, adjusted, unadjusted
