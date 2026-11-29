"""Y and MT converted to pgen filesets of complete variants only (ADR 0109, decisions 12-13; #519).

The one owner of the owner's Y and MT rules; `opengwasdb ld convert` runs it, and so do
`scripts/ld/build_hgdp1kgp.py` and opengwasdb-stores' panel materialisation. Phased v2 has
neither chromosome, so both come from gnomAD v3.1.2's unphased HGDP+1kGP callset, which has
missing calls; a build refuses a missing call (build-inputs §7), and no value is ever filled in.

- **Y** (owner rulings of 28 November 2026, with the orchestrator's clarification of the order and
  the universe): the keep file's males only (SEX 1 in the sex file; a kept sample of unknown sex
  is refused, since it is neither in a Y Store nor safely out of it), converted with
  `--update-sex` and `--set-invalid-haploid-missing`, so a heterozygous call in a male is
  missing. Then, in this order:
  1. the universe: PASS records with MAC ≥ 10 across all those males (MAC is the minor haploid
     count, over the males called);
  2. the **site cut**: a universe site missing in more than 5% of those males is dropped;
  3. the **male cut**: a male missing more than 2% of the remaining sites is dropped;
  4. complete variants only (`--geno 0`) and MAC ≥ 10, over the males kept.

  plink2's `--geno`/`--mind` alone cannot give this, since plink2 applies `--mind` first, and
  cutting males first keeps no EUR male. So plink2 converts every record (`<out>.all`), the rule
  is applied here to its calls, and a second plink2 pass writes `<out>` from the variants and
  males kept, with `--geno 0 --mac 10` again: plink2 must keep exactly what the rule kept, or the
  conversion stops.
- **MT**: the hard calls `opengwasdb ld mt-calls` writes (`opengwasdb.ld.build.mt_calls`), the
  keep file's samples less those with no chrM call at all (the calls' `samples_without_any_call`;
  owner ruling of 28 November 2026), then complete variants only and MAC ≥ 10.

What each step dropped (the records not PASS and below the universe's MAC by count; the sites
cut, the males cut, the incomplete variants and those below the MAC floor by ID or IID) and the
effective keep, `<out>.keep`, with its count and SHA-256, are written to `<out>.conversion.json`;
a build of `<out>` records the counts and the keep's hash in its provenance
(`variant_filters.ploidy.conversions`, ld-store §7). A fileset is current only when its stamp
records today's commands, source, keep, plink2 version, the rule with its thresholds and step
order, the engine's version, and Y's sex file or MT's uncovered samples (`_stamp`).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
from ogquery.ld.format import InputError

from opengwasdb.ld.build import BuildInputs, alleles
from opengwasdb.ld.build.conversion import (
    Plink2,
    ToolFailed,
    conversion_args,
    conversion_inputs,
    stamp_matches,
    write_stamp,
)
from opengwasdb.ld.build.inputs import (
    CHUNK_RECORDS,
    Records,
    Samples,
    fileset,
    psam_iids,
    read_keep,
    records,
)
from opengwasdb.ld.build.mt_calls import UNCOVERED, counts_path
from opengwasdb.ld.build.record import CONVERSION_KEY, CONVERTED, conversion_record, sha256
from opengwasdb.ld.build.variant_set import PASSING_FILTERS
from opengwasdb.ld.format import Conversion
from opengwasdb.ld.genotypes import Genotypes
from opengwasdb.store_reader.identity import VariantNormalisationError, normalise_chromosome
from opengwasdb.variants.ploidy import zones
from opengwasdb.version import __version__

#: The MAC floor on Y and MT: the build's own (`BuildInputs.mac_min_haploid`, owner ruling D6).
_MAC_MIN: Final = BuildInputs.mac_min_haploid
#: Y's site cut: a site missing in more than this share of the ancestry's males is dropped.
_SITE_MISSING_MAX: Final = Fraction(5, 100)
#: Y's male cut: a male missing more than this share of the remaining sites is dropped.
_MALE_MISSING_MAX: Final = Fraction(2, 100)
#: pgenlib's code for a missing hard call.
_MISSING: Final = -9
CHROMOSOMES: Final = CONVERTED
#: The order the Y rule's steps run in, and MT's; the stamp holds them (`_stamp`).
_Y_ORDER: Final = ("universe", "site_cut", "male_cut", "complete")
_MT_ORDER: Final = ("uncovered", "complete")
_Y_RULE: Final = (
    "owner rulings on #519, 28 November 2026: the keep file's males; universe = PASS records with "
    "MAC >= 10 (minor haploid count) across all of them; (1) drop sites missing in > 5% of those "
    "males; (2) drop males missing > 2% of the remaining sites; (3) complete variants only "
    "(--geno 0) with MAC >= 10 over the males kept. No value is filled in."
)
_MT_RULE: Final = (
    "owner rulings on #519, 28 November 2026: the keep file's samples less those with no chrM "
    "call (samples_without_any_call); complete variants only (--geno 0) with MAC >= 10. No value "
    "is filled in."
)


@dataclass(frozen=True)
class _Calls:
    """A fileset's hard calls, records × samples in pvar and psam order: 0 or 2 (one copy, REF or
    ALT, as plink2 writes a haploid call) or `_MISSING`; and each record's ID, position and
    FILTER."""

    ids: list[str]
    positions: npt.NDArray[np.int64]
    filters: list[str]
    iids: tuple[str, ...]
    g: npt.NDArray[np.int8]


@dataclass(frozen=True)
class _Cuts:
    """What the rule kept and what each step dropped, as masks over `_Calls`' records and
    samples. `universe` is the records the cuts start from; `site_cut` and `male_cut` are empty
    for MT."""

    passing: npt.NDArray[np.bool_]
    universe: npt.NDArray[np.bool_]
    site_cut: npt.NDArray[np.bool_]
    male_cut: npt.NDArray[np.bool_]
    incomplete: npt.NDArray[np.bool_]
    below_mac: npt.NDArray[np.bool_]

    @property
    def kept(self) -> npt.NDArray[np.bool_]:
        return self.universe & ~self.site_cut & ~self.incomplete & ~self.below_mac

    @property
    def samples(self) -> npt.NDArray[np.bool_]:
        return ~self.male_cut


def _over(missing: npt.NDArray[np.int64], of: int, limit: Fraction) -> npt.NDArray[np.bool_]:
    """Which counts exceed `limit` of `of`, in integers: missing / of > limit."""
    return np.asarray(missing * limit.denominator > limit.numerator * of, dtype=np.bool_)


def _dosages(g: npt.NDArray[np.int8]) -> npt.NDArray[np.float64]:
    """Hard calls as ALT dosages, a missing call NaN (left out of the counts, never REF)."""
    out = g.astype(np.float64)
    out[g == _MISSING] = np.nan
    return out


def _minor_allele_counts(
    calls: _Calls, chromosome: str, rows: npt.NDArray[np.bool_], sexes: alleles.Sexes, panel: str
) -> npt.NDArray[np.float64]:
    """Each of `rows`' MAC over `sexes`' samples (the columns of `calls.g` they name, in order):
    the smaller of its ALT and REF copies among the samples called, by `alleles.counts`."""
    picked = np.flatnonzero(rows)
    columns = np.array([calls.iids.index(iid) for iid in sexes.iids], dtype=np.intp)
    zone = zones(chromosome, calls.positions[picked])
    out = np.empty(len(picked), dtype=np.float64)
    for start in range(0, len(picked), CHUNK_RECORDS):
        at = picked[start : start + CHUNK_RECORDS]
        g = _dosages(calls.g[np.ix_(at, columns)])
        ids = [calls.ids[i] for i in at]
        alt, total = alleles.counts(zone[start : start + len(at)], g, sexes, ids, panel)
        out[start : start + len(at)] = np.minimum(alt, total - alt)
    return out


def _within(rows: npt.NDArray[np.bool_], values: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    """`values`, one per True of `rows`, spread back over every record (False elsewhere)."""
    out = np.zeros(len(rows), dtype=np.bool_)
    out[np.flatnonzero(rows)] = values
    return out


def _subset(sexes: alleles.Sexes, keep: npt.NDArray[np.bool_]) -> alleles.Sexes:
    iids = tuple(iid for iid, k in zip(sexes.iids, keep, strict=True) if k)
    return alleles.Sexes(iids, sexes.male[keep], sexes.known[keep])


def _complete(
    calls: _Calls, chromosome: str, sites: npt.NDArray[np.bool_], sexes: alleles.Sexes, panel: str
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Step (3): of `sites`, those with a missing call among `sexes`' samples (`--geno 0`), and
    then those complete but below the MAC floor over them."""
    columns = np.array([calls.iids.index(iid) for iid in sexes.iids], dtype=np.intp)
    missing = (calls.g[np.ix_(np.flatnonzero(sites), columns)] == _MISSING).any(axis=1)
    incomplete = _within(sites, missing)
    complete = sites & ~incomplete
    mac = _minor_allele_counts(calls, chromosome, complete, sexes, panel)
    return incomplete, _within(complete, mac < _MAC_MIN)


def _y_cuts(calls: _Calls, sexes: alleles.Sexes, panel: str) -> _Cuts:
    """The Y rule over `calls` (module docstring), in its order: universe, site cut, male cut,
    then complete variants and MAC over the males kept. `sexes` are `calls`' samples, all male."""
    alleles.require_males(sexes, panel)
    passing = np.array([f in PASSING_FILTERS for f in calls.filters], dtype=np.bool_)
    universe = _within(passing, _minor_allele_counts(calls, "Y", passing, sexes, panel) >= _MAC_MIN)
    missing = calls.g[np.flatnonzero(universe)] == _MISSING
    cut = _over(missing.sum(axis=1), len(calls.iids), _SITE_MISSING_MAX)
    site_cut = _within(universe, cut)
    sites = universe & ~site_cut
    male_cut = _over(missing[~cut].sum(axis=0), int((~cut).sum()), _MALE_MISSING_MAX)
    incomplete, below = _complete(calls, "Y", sites, _subset(sexes, ~male_cut), panel)
    return _Cuts(passing, universe, site_cut, male_cut, incomplete, below)


def _mt_cuts(calls: _Calls, panel: str) -> _Cuts:
    """The MT rule over `calls`, whose samples are the effective keep: complete variants only,
    then MAC over them. Every sample has one copy, so no sex is read."""
    n = len(calls.iids)
    unknown = alleles.Sexes(calls.iids, np.zeros(n, dtype=np.bool_), np.zeros(n, dtype=np.bool_))
    passing = np.array([f in PASSING_FILTERS for f in calls.filters], dtype=np.bool_)
    incomplete, below = _complete(calls, "MT", passing, unknown, panel)
    none = np.zeros(len(passing), dtype=np.bool_)
    return _Cuts(passing, passing, none, np.zeros(n, dtype=np.bool_), incomplete, below)


# ------------------------------------------------------------------------------ samples


def _y_males(keep: Path, sex: Path, panel: str) -> list[str]:
    """The keep file's males, in its order, by the sex file's SEX column (`alleles.sexes`, the
    psam reader); a kept sample of unknown sex, or a sex file that is not there, is refused."""
    kept = tuple(read_keep(keep, panel))
    sexes = alleles.sexes([sex], kept, panel)
    alleles.require_known(sexes, "Y", panel)
    return [iid for iid, male in zip(kept, sexes.male, strict=True) if male]


def _mt_samples(keep: Path, calls: Path, panel: str) -> tuple[list[str], list[str]]:
    """The keep file's samples with a chrM call, and those without one (in keep order), by the
    calls' `samples_without_any_call` (`mt_calls`), which must be beside them."""
    record = counts_path(calls)
    if not record.is_file():
        raise InputError(
            f"panel {panel}: {record} does not exist; MT's keep is the keep file less the samples "
            "with no chrM call, which `opengwasdb ld mt-calls` writes beside the calls"
        )
    uncovered = set(json.loads(record.read_text())[UNCOVERED])
    kept = read_keep(keep, panel)
    return [i for i in kept if i not in uncovered], [i for i in kept if i in uncovered]


# ------------------------------------------------------------------------------ reading


def _read_calls(prefix: Path, chromosome: str, panel: str) -> _Calls:
    """The hard calls of the fileset at `prefix`, every record on `chromosome`."""
    pvar, psam, pgen = (Path(f"{prefix}.{ext}") for ext in ("pvar", "psam", "pgen"))
    blocks = list(records(pvar, panel, info=False))
    _refuse_other_chromosomes(blocks, chromosome, pvar, panel)
    iids = tuple(psam_iids(psam, panel))
    count = sum(len(b) for b in blocks)
    with Genotypes(fileset(pgen, list(iids), None, panel)) as reader:
        if reader.variant_count != count:
            raise InputError(f"panel {panel}: {pgen.name} and {pvar.name} differ in records")
        g = reader.range_int8(0, count)
    ids, positions, filters = _columns(blocks)
    return _Calls(ids=ids, positions=positions, filters=filters, iids=iids, g=g)


def _columns(blocks: list[Records]) -> tuple[list[str], npt.NDArray[np.int64], list[str]]:
    """The records' IDs, positions and FILTER values, in pvar order."""
    ids: list[str] = []
    filters: list[str] = []
    positions = [np.empty(0, np.int64)]
    for block in blocks:
        ids.extend(block.ids)
        filters.extend(_filters(block))
        positions.append(block.pos)
    return ids, np.concatenate(positions), filters


def _filters(block: Records) -> list[str]:
    """A block's FILTER values; the conversion writes the column (`pvar-cols=filter`)."""
    if block.filter is None:
        raise InputError("a converted pvar has no FILTER column (build-inputs §3)")
    return block.filter


def _refuse_other_chromosomes(
    blocks: list[Records], chromosome: str, pvar: Path, panel: str
) -> None:
    labels = {c for b in blocks for c in b.chrom}
    if {_canonical(label, panel) for label in labels} - {chromosome}:
        raise InputError(f"panel {panel}: {pvar.name} holds {sorted(labels)}, not {chromosome}")


def _canonical(label: str, panel: str) -> str:
    try:
        return normalise_chromosome(label)
    except VariantNormalisationError as refused:
        raise InputError(f"panel {panel}: chromosome {label!r}: {refused}") from refused


# ------------------------------------------------------------------------------ recording


def _ids(calls: _Calls, mask: npt.NDArray[np.bool_]) -> list[str]:
    return [calls.ids[i] for i in np.flatnonzero(mask)]


def _iids(calls: _Calls, mask: npt.NDArray[np.bool_]) -> list[str]:
    return [calls.iids[i] for i in np.flatnonzero(mask)]


def _drops(calls: _Calls, cuts: _Cuts) -> dict[str, Any]:
    """Each step's drops, in the rule's order: counts for the records never in the universe,
    IDs (variants) and IIDs (males) for the rest."""
    steps: dict[str, Any] = {
        "records": len(calls.ids),
        "not_passing": int((~cuts.passing).sum()),
        "below_mac_across_all_samples": int((cuts.passing & ~cuts.universe).sum()),
        "universe": int(cuts.universe.sum()),
    }
    for name, mask in (
        ("site_cut", cuts.site_cut),
        ("incomplete", cuts.incomplete),
        ("below_mac", cuts.below_mac),
    ):
        steps[name] = {"variants": int(mask.sum()), "ids": _ids(calls, mask)}
    steps["male_cut"] = {"males": int(cuts.male_cut.sum()), "iids": _iids(calls, cuts.male_cut)}
    return steps


def _write_keep(path: Path, iids: Sequence[str]) -> None:
    path.write_text("#IID\n" + "".join(f"{iid}\n" for iid in iids))


# ------------------------------------------------------------------------------ converting


@dataclass(frozen=True)
class Job:
    """One conversion: `chromosome` (Y or MT) from `source` for the keep file's samples, to the
    fileset at `out`; Y reads `sex` (plink2's `--update-sex` file)."""

    chromosome: str
    source: Path
    keep: Path
    out: Path
    panel: str
    sex: Path | None = None

    def path(self, suffix: str) -> Path:
        return Path(f"{self.out}{suffix}")


def _first_keep(job: Job) -> tuple[list[str], list[str] | None]:
    """The samples the first pass converts, and for MT the kept samples left out for having no
    chrM call (None for Y)."""
    if job.chromosome == "Y":
        if job.sex is None:
            raise InputError(f"panel {job.panel}: Y needs the sex file (--sex)")
        return _y_males(job.keep, job.sex, job.panel), None
    if job.sex is not None:
        raise InputError(f"panel {job.panel}: MT takes no sex file: every sample has one copy")
    return _mt_samples(job.keep, job.source, job.panel)


def _first_args(job: Job) -> list[str]:
    """The first plink2 pass: build-inputs §3's conversion of every record, to `<out>.all`."""
    args = conversion_args(job.source, job.path(".all.keep"), job.path(".all"), job.sex)
    return [*args, "--set-invalid-haploid-missing"] if job.chromosome == "Y" else args


def _final_args(job: Job) -> list[str]:
    """The second pass: the kept variants and samples of `<out>.all`, which plink2 must keep
    whole under `--geno 0` and the MAC floor."""
    return [
        "--pfile",
        str(job.path(".all")),
        "--extract",
        str(job.path(".extract")),
        "--keep",
        str(job.path(".keep")),
        "--geno",
        "0",
        "--mac",
        str(_MAC_MIN),
        "--make-pgen",
        "pvar-cols=filter",
        "--out",
        str(job.out),
    ]


def _stamp(job: Job, plink2: Plink2) -> dict[str, str]:
    """Everything the fileset depends on: the commands, source, keep and plink2
    (`conversion_inputs`), the rule's prose, its parameters (the thresholds and the order of its
    steps), the engine's version, and Y's sex file or MT's uncovered samples. Any change forces
    a re-conversion."""
    inputs = conversion_inputs(plink2.binary, _first_args(job), job.source, job.keep)
    inputs["final"] = " ".join(_final_args(job))
    inputs["rule"] = _Y_RULE if job.chromosome == "Y" else _MT_RULE
    inputs["parameters"] = json.dumps(_parameters(job.chromosome), sort_keys=True)
    inputs["engine"] = __version__
    if job.sex is not None:
        inputs["sex"] = sha256(job.sex)
    if job.chromosome == "MT":
        inputs["uncovered"] = sha256(counts_path(job.source))
    return inputs


def _parameters(chromosome: str) -> dict[str, Any]:
    """The rule's thresholds and the order of its steps, as the stamp holds them."""
    if chromosome == "MT":
        return {"mac_min": _MAC_MIN, "order": list(_MT_ORDER)}
    return {
        "mac_min": _MAC_MIN,
        "site_missing_max": _percent(_SITE_MISSING_MAX),
        "male_missing_max": _percent(_MALE_MISSING_MAX),
        "order": list(_Y_ORDER),
    }


def _check_final(job: Job, kept_ids: list[str], kept_iids: list[str]) -> None:
    """plink2's fileset holds exactly the variants and samples the rule kept, or it stops."""
    got = [line.split("\t")[2] for line in _records(job.path(".pvar"))]
    if got != kept_ids:
        raise ToolFailed(
            f"panel {job.panel}: plink2 kept {len(got)} {job.chromosome} variants where the rule "
            f"kept {len(kept_ids)} (--geno 0 --mac {_MAC_MIN} disagree with the rule)"
        )
    if psam_iids(job.path(".psam"), job.panel) != kept_iids:
        raise ToolFailed(f"panel {job.panel}: plink2's psam is not the effective keep")


def _records(pvar: Path) -> list[str]:
    return [line for line in pvar.read_text().splitlines() if line and not line.startswith("#")]


def _cuts(job: Job, calls: _Calls) -> _Cuts:
    if job.chromosome == "MT":
        return _mt_cuts(calls, job.panel)
    assert job.sex is not None  # _first_keep refused Y without one
    return _y_cuts(calls, alleles.sexes([job.path(".all.psam")], calls.iids, job.panel), job.panel)


def _refuse_empty(job: Job, cuts: _Cuts) -> None:
    if not cuts.kept.any() or not cuts.samples.any():
        raise InputError(
            f"panel {job.panel}: the {job.chromosome} rule keeps {int(cuts.kept.sum())} variants "
            f"and {int(cuts.samples.sum())} samples; a fileset needs both"
        )


def _provenance(job: Job, steps: dict[str, Any], uncovered: list[str] | None) -> Conversion:
    """What a build of the fileset records of its conversion: the counts and hashes alone."""
    kept = steps["kept"]
    return {
        "chromosome": job.chromosome,
        "rule": _Y_RULE if job.chromosome == "Y" else _MT_RULE,
        "mac_min": _MAC_MIN,
        "site_missing_max": _percent(_SITE_MISSING_MAX) if job.chromosome == "Y" else None,
        "male_missing_max": _percent(_MALE_MISSING_MAX) if job.chromosome == "Y" else None,
        "records": steps["records"],
        "not_passing": steps["not_passing"],
        "below_mac_across_all_samples": steps["below_mac_across_all_samples"],
        "universe": steps["universe"],
        "site_cut": steps["site_cut"]["variants"],
        "male_cut": steps["male_cut"]["males"],
        "uncovered": None if uncovered is None else len(uncovered),
        "incomplete": steps["incomplete"]["variants"],
        "below_mac": steps["below_mac"]["variants"],
        "variants": kept["variants"],
        "samples": kept["samples"],
        "keep_sha256": kept["keep_sha256"],
        "samples_sha256": kept["samples_sha256"],
    }


def _decide(job: Job, uncovered: list[str] | None) -> dict[str, Any]:
    """Apply the rule to `<out>.all`, write the extract and the effective keep, and return the
    record of what it dropped and kept."""
    calls = _read_calls(job.path(".all"), job.chromosome, job.panel)
    cuts = _cuts(job, calls)
    _refuse_empty(job, cuts)
    kept_ids = _ids(calls, cuts.kept)
    if len(set(kept_ids)) != len(kept_ids):
        raise InputError(f"panel {job.panel}: a kept {job.chromosome} variant ID repeats")
    job.path(".extract").write_text("".join(f"{i}\n" for i in kept_ids))
    kept_iids = _iids(calls, cuts.samples)
    _write_keep(job.path(".keep"), kept_iids)
    steps: dict[str, Any] = _drops(calls, cuts)
    if uncovered is not None:
        steps["uncovered"] = {"samples": len(uncovered), "iids": uncovered}
    steps["kept"] = {
        "variants": len(kept_ids),
        "samples": len(kept_iids),
        "keep": job.path(".keep").name,
        "keep_sha256": sha256(job.path(".keep")),
        "samples_sha256": Samples(tuple(kept_iids)).sha256(),
    }
    return {
        "chromosome": job.chromosome,
        "panel": job.panel,
        **steps,
        CONVERSION_KEY: _provenance(job, steps, uncovered),
    }


def convert(job: Job, plink2: Plink2) -> dict[str, Any]:
    """Convert `job` (module docstring) and return its record, also at `<out>.conversion.json`;
    a fileset whose stamp matches today's inputs is not converted again."""
    if job.chromosome not in CHROMOSOMES:
        raise InputError(f"panel {job.panel}: converts Y or MT, not {job.chromosome}")
    first_samples, uncovered = _first_keep(job)
    inputs = _stamp(job, plink2)
    record_path = conversion_record(Path(f"{job.out}.pgen"))
    if stamp_matches(job.out, inputs) and record_path.is_file():
        return dict(json.loads(record_path.read_text()))
    job.path(".stamp.json").unlink(missing_ok=True)
    job.out.parent.mkdir(parents=True, exist_ok=True)
    _write_keep(job.path(".all.keep"), first_samples)
    plink2.run(_first_args(job), job.path(".all.run.log"))
    record = {**_decide(job, uncovered), "inputs": inputs}
    plink2.run(_final_args(job), job.path(".run.log"))
    _check_final(job, job.path(".extract").read_text().split(), _keep_iids(job))
    record_path.write_text(json.dumps(record, indent=1) + "\n")
    for leftover in ("pgen", "pvar", "psam", "log", "keep"):
        job.path(f".all.{leftover}").unlink(missing_ok=True)
    write_stamp(job.out, inputs)
    return record


def _percent(share: Fraction) -> str:
    return f"{share * 100}%"


def _keep_iids(job: Job) -> list[str]:
    return job.path(".keep").read_text().split()[1:]


def summary(record: dict[str, Any]) -> dict[str, Any]:
    """`record` without its ID and IID lists, its inputs and its provenance copy: the counts a
    terminal reads."""
    return {k: _without_lists(v) for k, v in record.items() if k not in ("inputs", CONVERSION_KEY)}


def _without_lists(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    return {k: v for k, v in value.items() if k not in ("ids", "iids")}
