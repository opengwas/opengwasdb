"""Allele counts by ploidy: what a build's MAC filter and `a1_frequency` count (ADR 0109; #519).

A pgen holds each call as an ALT dosage 0, 1 or 2. A sample with one copy of the chromosome at a
record (a male outside X's pseudoautosomal regions, anyone on Y or MT) is written homozygous, so
its dosage is 0 or 2: that is the 0/2 coding the owner ruled for males' non-PAR X (D1), and r is
computed on those dosages unchanged. What changes is what an allele is: such a sample carries one,
so its ALT count is its dosage / 2, and the record's allele total is the sum of the samples'
copies, not twice the samples.

- `opengwasdb.variants.ploidy` says which zone a record is in.
- `Sexes` is the kept samples' sex, from the psam's SEX column (1 male, 2 female), in the sample
  order. A record outside X's PARs needs every kept sample's sex; Y needs every kept sample male.
- `counts` gives each record's ALT allele count and allele total, refusing a one-copy sample whose
  dosage is not 0 or 2 (a heterozygous call where there is one copy is an input error, not a
  genotype to count). A missing dosage (NaN) is left out of both.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
from ogquery.ld.format import InputError
from ogquery.ld.genotypes.layout import FEMALE, MALE, known_sexes

from opengwasdb.variants.ploidy import Zone

#: plink's psam SEX codes: MALE and FEMALE are ogquery's (`ogquery.ld.genotypes.layout`, their
#: one owner, which a Genotype Store's validation reads too); what
#: `scripts/ld/make_sex_file.py` writes and every reader here reads. Anything but MALE or FEMALE
#: (0, NA, a blank) is unknown; UNKNOWN is the code a writer gives a sample whose sex it does not
#: know.
UNKNOWN: Final = "0"


@dataclass(frozen=True)
class Sexes:
    """The kept samples' sex in the sample order: `male`, and `known` (False where the psam
    gives no sex or has no SEX column)."""

    iids: tuple[str, ...]
    male: npt.NDArray[np.bool_]
    known: npt.NDArray[np.bool_]

    @property
    def males(self) -> int:
        return int((self.male & self.known).sum())

    @property
    def females(self) -> int:
        return int((~self.male & self.known).sum())

    def subset(self, at: npt.NDArray[np.bool_] | npt.NDArray[np.int64]) -> Sexes:
        """These sexes at `at`, a selection (booleans) or positions, in that order: the one way
        a mask's or a rule's samples take their sexes (`passes.Plan.sexes_of`, `haploid`)."""
        positions = np.flatnonzero(at) if at.dtype == np.bool_ else at
        return Sexes(
            tuple(self.iids[int(i)] for i in positions), self.male[positions], self.known[positions]
        )


def sexes(psams: list[Path], iids: tuple[str, ...], panel: str) -> Sexes:
    """The kept samples' sex from every fileset's psam (`known_sexes`, ogquery's one owner): a
    sample two psams give different known sexes is refused, since one of them is wrong and a build
    cannot say which."""
    found = known_sexes(psams, panel=panel)
    codes = [found.get(iid, "") for iid in iids]
    return Sexes(
        iids,
        np.array([c == MALE for c in codes], dtype=np.bool_),
        np.array([c in (MALE, FEMALE) for c in codes], dtype=np.bool_),
    )


def require_known(sexes: Sexes, chromosome: str, panel: str) -> None:
    """Refuse a chromosome that needs sex when any kept sample's sex is unknown."""
    unknown = [iid for iid, k in zip(sexes.iids, sexes.known, strict=True) if not k]
    if unknown:
        raise InputError(
            f"panel {panel}: chromosome {chromosome} needs every kept sample's sex, and the psam "
            f"gives {len(unknown)} none (SEX 1 or 2), such as {', '.join(unknown[:3])}: a male's "
            "copies differ from a female's (ADR 0109)"
        )


def require_males(sexes: Sexes, panel: str, keep: str = "the keep file") -> None:
    """Refuse Y unless every kept sample is male: a female has no Y, and an LD Store has one
    sample axis, so Y is built from a males-only keep file (ADR 0109). `keep` names the samples'
    source in the refusal: a masked Y fileset's is its Effective Keep (#538)."""
    require_known(sexes, "Y", panel)
    females = [iid for iid, m in zip(sexes.iids, sexes.male, strict=True) if not m]
    if females:
        raise InputError(
            f"panel {panel}: chromosome Y is built from males only, and {keep} holds "
            f"{len(females)} female(s), such as {', '.join(females[:3])}: build Y from a keep "
            "file of the panel's males (ADR 0109)"
        )


def _one_copy(zone: Zone, sexes: Sexes) -> npt.NDArray[np.bool_]:
    """Which samples carry one copy in `zone`."""
    if zone is Zone.DIPLOID:
        return np.zeros(len(sexes.iids), dtype=np.bool_)
    if zone is Zone.X_HEMIZYGOUS:
        return sexes.male.copy()
    return np.ones(len(sexes.iids), dtype=np.bool_)


def counts(
    zone_codes: npt.NDArray[np.int8],
    g: npt.NDArray[np.float64],
    sexes: Sexes,
    ids: list[str],
    panel: str,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Each record's ALT allele count and allele total (records × samples dosages `g`, in the
    sample order; `zone_codes` per record). A one-copy sample's dosage must be 0 or 2.

    A missing dosage (NaN) is a sample with no call at that record: it is left out of both the
    ALT count and the allele total, never counted as REF, so the total is the copies of the
    samples called there. A build refuses a missing call before it counts (build-inputs §7); a
    conversion counts over the calls it has (`opengwasdb.ld.build.haploid`)."""
    alt = np.empty(len(g), dtype=np.float64)
    total = np.empty(len(g), dtype=np.float64)
    for code in np.unique(zone_codes):
        zone = Zone(int(code))
        rows = np.flatnonzero(zone_codes == code)
        one = _one_copy(zone, sexes)
        part = g[rows]
        _refuse_heterozygous(
            part[:, one], [ids[i] for i in rows], np.flatnonzero(one), sexes, panel
        )
        weights = np.where(one, 0.5, 1.0)
        called = ~np.isnan(part)
        alt[rows] = np.nansum(part * weights, axis=1)
        total[rows] = 2.0 * (called @ weights)
    return alt, total


def _refuse_heterozygous(
    calls: npt.NDArray[np.float64],
    ids: list[str],
    columns: npt.NDArray[np.intp],
    sexes: Sexes,
    panel: str,
) -> None:
    bad = (calls != 0) & (calls != 2) & ~np.isnan(calls)
    if not bad.any():
        return
    row, column = (int(x[0]) for x in np.nonzero(bad))
    raise InputError(
        f"panel {panel}: record {ids[row]} gives sample {sexes.iids[int(columns[column])]} dosage "
        f"{calls[row, column]:g} where it is hemizygous (one copy), so 0 or 2 is all it can be "
        "(ADR 0109: one copy is coded 0/2)"
    )
