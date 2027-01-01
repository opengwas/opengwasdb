"""Allele-flipped EAF detection at build time (issue #115, ADR 0037 §6).

`GCST003566.h.tsv.gz` — one of the ten Analyses in the
`gwas-catalog-eur-hybrid` pilot — reports `effect_allele_frequency` against
the *other* allele. Nothing in the pipeline could have caught it: until
ADR 0036 no store retained EAF at all, and now that one does, a store built
from that source would carry a systematically wrong frequency for every
variant, with nothing in the row to say so. A user filtering on MAF reads
`0.42` where the truth is `0.58` — worse than a missing value, because it
looks like an answer.

The check is a correlation, not a threshold on differences. Each Analysis's
A1-oriented EAF is correlated against a reference's over the overlapping
variants; `r < 0` fails the build. The separation is unambiguous and, crucially,
population bottlenecking does not confuse it: FinnGen's frequencies differ from
EUR reference data by up to 3000× in magnitude (ADR 0037's max log-residual of
8.07, the Finnish founder effect) yet still correlate at r = +0.995, because a
bottleneck changes magnitudes, not direction. An absolute-difference threshold
would flag that cohort; this does not.

Three things this module refuses to do quietly:

* **Interpret a correlation it has no business interpreting.** Too few
  overlapping variants, or a variant sample with almost no frequency spread
  (a near-monomorphic slice correlates meaninglessly), yields `unverified`
  — never `passed`.
* **Trust a reference it has not checked.** A panel column that is minor
  allele frequency rather than allele-oriented EAF is symmetric about 0.5 and
  would correlate a flipped Analysis at r ≈ +1. `load_eaf_reference` refuses a
  reference that reports a frequency above 0.5 for only a negligible fraction
  of its variants.
* **Guess which Analysis is wrong.** With no authoritative panel, the consensus
  of the other Analyses can prove that Analyses disagree; it cannot say which
  one is misreporting. A disagreeing multi-Analysis build therefore fails
  rather than picking a side.

Each Analysis is correlated over a sample of **its own** variants, not of the
store's variant axis. The distinction is not cosmetic: `GCST90199621` in the
metabolome pilot covers 0.8% of its store's axis and drew 89 of 20,000
axis-sampled sites against the EUR panel — too few to conclude anything —
where 20,000 of its own variants are ample. The sample is a deterministic
bottom-k by hash, so a build and a later audit of the same store agree without
either persisting the list.

`opengwasdb.build.phenotype_sd`'s shape: pure computation over the values the
builder already has in hand, no store awareness and no source-file I/O beyond
reading the reference, so it is testable against synthetic data with a known
answer. The builders call `verify_eaf_orientation` after their resolve pass and
before any statistic array is written — a build that is going to fail should
fail before it spends an hour writing zarr.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import heapq
import logging
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.encoding.timing import log_phase
from opengwasdb.model.analyses import Analysis
from opengwasdb.model.enums import EafOrientationMethod, EafOrientationOutcome, EafSource
from opengwasdb.model.ld_panel_files import (
    chromosome_tables,
    list_chromosomes,
    panel_file_opener,
    panel_input_io,
)
from opengwasdb.store_reader.identity import VariantNormalisationError
from opengwasdb.variants.cpra import panel_view
from opengwasdb.variants.normalise import orient_to_canonical

log = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_MIN_OVERLAP",
    "DEFAULT_MIN_VARIANCE",
    "DEFAULT_SAMPLE_SITES",
    "EafOrientationError",
    "EafOrientationMethod",
    "EafOrientationOutcome",
    "EafOrientationReport",
    "EafReference",
    "EafReferenceError",
    "FrequencyCorrelation",
    "OrientationEvidence",
    "MIN_FRACTION_ABOVE_HALF",
    "alt_reference",
    "apply_orientation_evidence",
    "check_eaf_orientation",
    "correlate_frequencies",
    "enforce_eaf_orientation",
    "iter_eaf_reference",
    "panel_frequency_ids",
    "load_eaf_reference",
    "sample_column",
    "select_rows",
    "select_sites",
    "site_hash",
    "site_hashes",
    "verify_eaf_orientation",
]

# How many variants each Analysis's correlation is computed over. Per Analysis,
# not per store: an Analysis covering 0.8% of the store's variant axis -- a
# filtered cis+signals Analysis in the metabolome pilot, say -- draws 89 hits
# from a 20,000-variant sample of the *axis*, which is not enough to say
# anything, while 20,000 of its own variants is ample. The measured separation
# (|r| > 0.99 either way) is nowhere near needing more, and the bound is what
# keeps the reference load affordable on a genome-scale build.
DEFAULT_SAMPLE_SITES = 20_000

# Below this many overlapping variants the correlation is not interpreted at
# all. Not a power calculation: at r ≈ ±0.999 a few dozen variants would
# already separate the two cases. It is a guard against reading a sign off a
# handful of sites that happen to overlap for a reason — a single region, one
# chromosome arm — rather than off the Analysis as a whole.
DEFAULT_MIN_OVERLAP = 500

# Minimum variance of the frequencies on *both* sides of the correlation. A
# slice of near-monomorphic variants (all EAF ≈ 0.99) has essentially no
# spread, so its correlation is dominated by noise and its sign says nothing.
# 0.005 is sd ≈ 0.07; a genuine genome-wide sample sits around 0.12.
DEFAULT_MIN_VARIANCE = 0.005

# Fewer Analyses than this and there is no consensus to speak of: with two, a
# disagreement is symmetric and neither side is more credible than the other.
MIN_CONSENSUS_ANALYSES = 3

# The fraction of a reference's variants that must report a frequency above 0.5
# for it to be allele-oriented EAF rather than minor allele frequency. A real
# panel sits near half (the UKB EUR panel: 0.4998 over 9.85M variants); a MAF
# column sits at zero. Deliberately a fraction rather than "the maximum exceeds
# 0.5", which a single rounded row would satisfy.
MIN_FRACTION_ABOVE_HALF = 0.01

# Columns of the LD reference panel's per-block variant tables
# (`ld_dir/{ancestry}/{chr}/{block}.tsv`, see `opengwasdb.completion.ld_panel`).
_PANEL_BLOCK_COLUMNS = ("CHR", "BP", "EA", "OA", "EAF")


class EafReferenceError(ValueError):
    """Raised when a supplied EAF reference cannot be trusted as one."""


class EafOrientationError(RuntimeError):
    """Raised when a build's EAF orientation check does not pass."""


@dataclass(frozen=True)
class EafReference:
    """A1-oriented reference frequencies, restricted to the sampled sites.

    `checksum` and `n_variants` describe the *whole* reference, not the
    retained sample: they are the identity a store records so that validation
    can check the recorded evidence long after the panel itself has moved or
    gone (issue #115 — standalone validation cannot depend on an external
    panel still being available). `fraction_above_half` is likewise over every
    row read, and is what distinguishes an allele-oriented EAF column from a
    MAF one.
    """

    reference_id: str
    checksum: str
    n_variants: int
    fraction_above_half: float
    eaf: Mapping[str, float]


@dataclass(frozen=True)
class OrientationEvidence:
    """One Analysis's outcome, and the evidence it was reached from."""

    analysis_id: str
    outcome: EafOrientationOutcome
    n_overlap: int
    r: float
    note: str = ""
    # False when the Analysis stores no frequency at all. Such an Analysis is
    # `unverified` — there is no checked column here — but it is not an
    # unverifiable *frequency*, so it never blocks a build the way one is
    # entitled to.
    stores_eaf: bool = True
    # True when the Analysis's frequencies are the LD panel's (`eaf_source =
    # reference_panel`, ADR 0123). It is `unverified` whatever the baseline, since
    # those frequencies agree with any panel of their ancestry by construction, and
    # that is not a failure to verify: it never blocks a build either.
    panel_frequencies: bool = False

    def to_dict(self) -> dict[str, Any]:
        record = {
            "analysis_id": self.analysis_id,
            "outcome": self.outcome.value,
            "n_overlap": self.n_overlap,
            "r": None if not np.isfinite(self.r) else round(float(self.r), 6),
            "stores_eaf": self.stores_eaf,
            "note": self.note,
        }
        # Only where it is so, so a build with no panel Analysis records what it did.
        if self.panel_frequencies:
            record["eaf_source"] = EafSource.REFERENCE_PANEL.value
        return record


@dataclass(frozen=True)
class EafOrientationReport:
    """Every Analysis's evidence, plus what it was all compared against."""

    method: EafOrientationMethod
    evidence: tuple[OrientationEvidence, ...]
    reference_id: str = ""
    reference_checksum: str = ""
    n_reference_variants: int = 0
    n_sites: int = 0
    min_overlap: int = DEFAULT_MIN_OVERLAP
    min_variance: float = DEFAULT_MIN_VARIANCE

    @property
    def failures(self) -> tuple[OrientationEvidence, ...]:
        return tuple(e for e in self.evidence if e.outcome is EafOrientationOutcome.FAILED)

    @property
    def unverified(self) -> tuple[OrientationEvidence, ...]:
        """Analyses whose stored frequencies could not be verified.

        Excludes Analyses that store no frequency: nothing about those is
        unverified, and folding them in here would bury the ones that are. Excludes
        those whose frequencies are the LD panel's too (`panel_frequencies`): those
        were never put to the check, which is not the same as failing to pass it.
        """
        return tuple(
            e
            for e in self.evidence
            if e.outcome is EafOrientationOutcome.UNVERIFIED and e.stores_eaf
            and not e.panel_frequencies
        )

    @property
    def panel_frequencies(self) -> tuple[OrientationEvidence, ...]:
        """Analyses whose stored frequencies are the LD panel's, left unchecked."""
        return tuple(e for e in self.evidence if e.panel_frequencies)

    def provenance(self, *, allow_unverified: bool = False) -> dict[str, Any]:
        """The `provenance["eaf_orientation"]` sub-dict a store records.

        Everything validation needs to re-read the outcome without the
        reference: what was compared against what, over how many variants,
        with what result, and whether an operator overrode an unverified
        outcome deliberately.
        """
        return {
            "method": self.method.value,
            "reference_id": self.reference_id,
            "reference_checksum": self.reference_checksum,
            "n_reference_variants": self.n_reference_variants,
            "n_sites": self.n_sites,
            "min_overlap": self.min_overlap,
            "min_variance": self.min_variance,
            "allow_unverified": bool(allow_unverified),
            "analyses": [e.to_dict() for e in self.evidence],
        }


# ── Deterministic site selection ─────────────────────────────────────────────


def site_hash(alid: str) -> int:
    """One variant's stable sampling hash — the rule `select_sites`,
    `site_hashes` and `select_rows` all agree on."""
    return int.from_bytes(hashlib.blake2b(alid.encode("utf-8"), digest_size=8).digest(), "big")


def select_sites(alids: Iterable[str], *, k: int = DEFAULT_SAMPLE_SITES) -> list[str]:
    """The `k` variants the correlation is computed over, chosen deterministically.

    A bottom-`k`-by-hash sample: uniform over the input, identical for two runs
    over the same variant set, and — unlike "the first k" or "every nth" —
    independent of the order the caller happens to iterate in, so a build and a
    later audit of the same store agree without either persisting the list.
    Fewer than `k` inputs returns all of them.
    """
    if k <= 0:
        return []
    heap: list[tuple[int, str]] = []
    for alid in alids:
        key = (-site_hash(alid), alid)
        if len(heap) < k:
            heapq.heappush(heap, key)
        elif key > heap[0]:
            heapq.heapreplace(heap, key)
    return sorted(alid for _h, alid in heap)


def site_hashes(alids: Sequence[str]) -> np.ndarray:
    """`select_sites`' hash for every variant on a store's axis, computed once.

    A Dense or Hybrid builder holds row indices into a shared axis, not ALIDs,
    and hashing every Analysis's ALIDs separately would mean hashing the axis
    once per Analysis — 22 billion hashes on the largest store here. Hashing
    the axis once and indexing into the result is the same selection, in about
    ten seconds.
    """
    return np.fromiter(
        (site_hash(alid) for alid in alids), dtype=np.uint64, count=len(alids)
    )


def select_rows(hashes: np.ndarray, rows: np.ndarray, *, k: int) -> np.ndarray:
    """The `k` of `rows` `select_sites` would have chosen, given `site_hashes`.

    Same bottom-`k`-by-hash rule, vectorised over row indices. Returned sorted
    by row so a caller's gather stays in axis order.
    """
    if k <= 0 or rows.size == 0:
        return np.empty(0, dtype=rows.dtype)
    if rows.size <= k:
        return np.sort(rows)
    row_hashes = hashes[rows]
    smallest = np.argpartition(row_hashes, k - 1)[:k]
    return np.sort(rows[smallest])


def sample_column(
    rows: np.ndarray,
    eaf: np.ndarray,
    alids: Sequence[str],
    hashes: np.ndarray,
    *,
    k: int = DEFAULT_SAMPLE_SITES,
) -> dict[str, float]:
    """`{alid: eaf}` for up to `k` of one Analysis's own EAF-carrying variants.

    Builders hold a resolved column as parallel `(row, eaf)` arrays over a
    shared axis, so this takes that shape directly rather than making every
    caller build a dict of ten million entries to throw all but twenty thousand
    of away. Non-finite frequencies are dropped *before* the sample is drawn:
    an Analysis whose source reported no frequency at some variant has NaN
    there, NaN is not evidence, and sampling first would spend the budget on
    variants that carry none.
    """
    selected, values = sample_column_rows(rows, eaf, hashes, k=k)
    return {
        alids[row]: float(value)
        for row, value in zip(selected.tolist(), values.tolist(), strict=True)
    }


def sample_column_rows(
    rows: np.ndarray,
    eaf: np.ndarray,
    hashes: np.ndarray,
    *,
    k: int = DEFAULT_SAMPLE_SITES,
) -> tuple[np.ndarray, np.ndarray]:
    """The `(row, eaf)` pairs `sample_column` reports, as parallel arrays.

    The encoding tree measures its residual spread on the same sample the
    orientation check uses (issue #116): both want "this Analysis's own
    frequencies at a deterministic set of variants", the selection is by
    variant hash so the same variants are drawn in every Analysis that carries
    them, and drawing it twice would cost a second pass over the spills.
    """
    if rows.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    with_eaf = rows[np.isfinite(eaf)]
    if with_eaf.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    selected = select_rows(hashes, with_eaf, k=k)
    lookup = dict(zip(rows.tolist(), eaf.tolist(), strict=True))
    values = np.fromiter(
        (lookup[row] for row in selected.tolist()), dtype=np.float64, count=len(selected)
    )
    return np.asarray(selected, dtype=np.int64), values


# ── Reference loading ────────────────────────────────────────────────────────


def _iter_panel_directory(
    root: Path, ancestry: str, *, required: bool = True
) -> Iterator[tuple[str, float]]:
    """A1-oriented `(alid, eaf)` from an LD reference panel's block tables.

    The layout `opengwasdb.completion.ld_panel` already reads:
    `{root}/{ancestry}/{chr}/{block}.tsv`, with `CHR`/`BP`/`EA`/`OA`/`EAF`
    columns. Blocks overlap, so a variant may be read more than once; the
    values agree, and the file order is sorted, so the checksum is
    deterministic either way. Files directly under the ancestry directory
    (the panel's own block lookup table) are not block tables and are skipped.

    `required=False` says the caller is *asking* this panel whether it has
    frequencies rather than depending on it for them: a panel with no `EAF`
    column, no ancestry directory, or no block tables yields nothing instead of
    failing. An LD panel is supplied for imputation and its frequencies are
    optional (`completion.ld_panel` already reads a missing one as NaN), so
    Reference Completion asks and stores NaN for whatever the panel does not
    answer (issue #113). The orientation check at build time asks with
    `required=True`, because there the operator supplied the file *as* an EAF
    reference and one that holds no frequencies is not one.
    """
    ancestry_dir = root / ancestry
    chromosomes = list_chromosomes(root, ancestry)
    if not chromosomes and not ancestry_dir.is_dir():
        if not required:
            return
        raise EafReferenceError(
            f"EAF reference {root} has no {ancestry!r} subdirectory; "
            f"present: {sorted(p.name for p in root.iterdir() if p.is_dir())}"
        )
    block_files = sorted(
        (table for chrom in chromosomes
         for table in chromosome_tables(root, ancestry, chrom)),
        key=lambda p: (p.parent.name, p.name),
    )
    if not block_files:
        if not required:
            return
        raise EafReferenceError(f"EAF reference {ancestry_dir} contains no block tables")
    for path in block_files:
        with (
            panel_input_io(path),
            open(path, newline="", encoding="utf-8", opener=panel_file_opener) as handle,
        ):
            reader = csv.DictReader(handle, delimiter="\t")
            fields = reader.fieldnames or ()
            missing = [c for c in _PANEL_BLOCK_COLUMNS if c not in fields]
            if missing == ["EAF"] and not required:
                # A panel with no frequencies, not a broken one. Its variants
                # simply contribute none, and their imputed cells read NaN.
                continue
            if missing:
                raise EafReferenceError(
                    f"EAF reference block {path} is missing column(s): {', '.join(missing)}"
                )
            for row in reader:
                oriented = _orient_row(row["CHR"], row["BP"], row["EA"], row["OA"], row["EAF"])
                if oriented is not None:
                    yield oriented


def panel_a1_eaf(
    root: str | Path, ancestry: str, *, required: bool = True
) -> dict[str, float]:
    """`{canonical ALID: A1-oriented EAF}` for one ancestry of an LD panel.

    Reference Completion needs this to store a per-variant `eaf_reference` for
    its imputed cells (ADR 0037 §4). It is read through the same orientation as
    the build-time check (§9.1) rather than off `LDBlock.eaf`, because a block
    carries its frequency against the panel's own `EA` column while its `SNP`
    column is canonicalised to A1 = min(ref, alt) -- and the two are not always
    the same allele. Reading it any other way would store `1 - f` for a share of
    the panel, which is exactly the defect §9.1 exists to catch.

    `required=False` returns `{}` for a panel that has no frequencies to give,
    rather than failing: see `_iter_panel_directory`.
    """
    return dict(_iter_panel_directory(Path(root), ancestry, required=required))


def _iter_panel_table(path: Path) -> Iterator[tuple[str, float]]:
    """A1-oriented `(alid, eaf)` from a single reference table.

    Either an `alid` column with an already-A1-oriented `eaf` (the shape a
    store's own variant table exports), or explicit
    `chromosome`/`position`/`effect_allele`/`other_allele` columns whose `eaf`
    describes the effect allele and is oriented here. Column names are matched
    case-insensitively, so the LD panel's own upper-case spelling also reads.
    """
    opener: Any = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = {name.lower(): name for name in (reader.fieldnames or ())}
        eaf_col = fields.get("eaf") or fields.get("effect_allele_frequency")
        if eaf_col is None:
            raise EafReferenceError(
                f"EAF reference {path} has no 'eaf' or 'effect_allele_frequency' column"
            )
        alid_col = fields.get("alid")
        allele_cols = tuple(
            fields.get(name)
            for name in ("chromosome", "position", "effect_allele", "other_allele")
        )
        if alid_col is None and any(c is None for c in allele_cols):
            raise EafReferenceError(
                f"EAF reference {path} needs either an 'alid' column or "
                "chromosome/position/effect_allele/other_allele columns"
            )
        for row in reader:
            if alid_col is not None:
                alid = (row.get(alid_col) or "").strip()
                eaf = _parse_frequency(row[eaf_col])
                if eaf is not None and alid.count(":") == 3:
                    yield alid, eaf
                continue
            chrom, pos, effect, other = (row[str(c)] for c in allele_cols)
            oriented = _orient_row(chrom, pos, effect, other, row[eaf_col])
            if oriented is not None:
                yield oriented


def _orient_row(
    chromosome: str, position: str, effect: str, other: str, raw_eaf: str
) -> tuple[str, float] | None:
    eaf = _parse_frequency(raw_eaf)
    if eaf is None:
        return None
    try:
        # A table of effect and other alleles declares no reference, so it
        # places no indel (ADR 0079); its `alid` column is read as written.
        orientation = orient_to_canonical(
            chromosome, position, effect, other, other_is_reference=False
        )
    except VariantNormalisationError:
        return None
    return orientation.variant.alid, (1.0 - eaf if orientation.flipped else eaf)


def _parse_frequency(value: str | None) -> float | None:
    """A reference table's own frequency, `0` and `1` included.

    Deliberately not `parse_af`: that rule treats exactly 0 or 1 as missing
    because a GWAS source reporting them is almost always a placeholder (stores
    #176), whereas a reference panel's fixed site is real evidence for
    orientation.
    """
    if not value:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not (0.0 <= parsed <= 1.0):
        return None
    return parsed


def iter_eaf_reference(
    path: str | Path, *, ancestry: str | None = None
) -> Iterator[tuple[str, float]]:
    """Every A1-oriented `(alid, eaf)` in a reference frequency source.

    `path` is either an LD reference panel directory (`ancestry` required, e.g.
    `/data/opengwasdb/reference/ukb-hg38` with `EUR`) or a single table with an
    `eaf` column. This is the one implementation of "where does a reference
    frequency come from and how is it oriented", shared by the build's EAF
    orientation check (`load_eaf_reference` below) and phenotype-SD estimation
    from reference MAF (issue #176), so neither grows its own drifting copy.
    """
    reference_path = Path(path)
    log.info(
        "EAF reference source: %s%s",
        reference_path,
        f" (ancestry {ancestry})" if reference_path.is_dir() else " (table)",
    )
    if reference_path.is_dir():
        if not ancestry:
            raise EafReferenceError(
                f"EAF reference {reference_path} is a panel directory, which needs an ancestry "
                "to select a population from (e.g. EUR)"
            )
        yield from _iter_panel_directory(reference_path, ancestry)
    else:
        if not reference_path.exists():
            raise EafReferenceError(f"EAF reference {reference_path} does not exist")
        yield from _iter_panel_table(reference_path)


def load_eaf_reference(
    path: str | Path,
    sites: Iterable[str] | None,
    *,
    ancestry: str | None = None,
    min_rows_for_orientation_check: int = DEFAULT_MIN_OVERLAP,
) -> EafReference:
    """Load A1-oriented reference frequencies at `sites`, and check them.

    `path` is either an LD reference panel directory (`ancestry` required, e.g.
    `/data/opengwasdb/reference/ukb-hg38` with `EUR`) or a single table with an
    `eaf` column. The whole reference is streamed — every row contributes to
    the checksum and to the fraction-above-0.5 check — but only the sites the
    Analyses' samples actually name are retained, so a 9-million-variant panel
    costs a dict the size of the sample rather than of the panel. ``sites`` None keeps
    every row, for a caller with more samples to check than one.

    Raises `EafReferenceError` when the reference is empty, or when only a
    negligible fraction of its rows report a frequency above 0.5. That second
    case is minor allele frequency wearing an EAF column's name: it is
    symmetric about 0.5, so it would correlate a flipped Analysis at r ≈ +1 and
    certify the exact defect this check exists to find. A fraction rather than
    a maximum, so one rounded row cannot wave a MAF column through.
    """
    reference_path = Path(path)
    wanted = None if sites is None else set(sites)
    rows = iter_eaf_reference(reference_path, ancestry=ancestry)
    reference_id = (
        f"{reference_path}#{ancestry}" if reference_path.is_dir() else str(reference_path)
    )

    digest = hashlib.sha256()
    kept: dict[str, float] = {}
    n_variants = 0
    n_above_half = 0
    with log_phase(log, "EAF reference load"):
        for alid, eaf in rows:
            n_variants += 1
            digest.update(f"{alid}\t{eaf:.6f}\n".encode())
            if eaf > 0.5:
                n_above_half += 1
            if wanted is None or alid in wanted:
                kept[alid] = eaf
    fraction_above_half = n_above_half / n_variants if n_variants else 0.0

    if n_variants == 0:
        raise EafReferenceError(f"EAF reference {reference_id} yielded no usable rows")
    if (
        n_variants >= min_rows_for_orientation_check
        and fraction_above_half < MIN_FRACTION_ABOVE_HALF
    ):
        raise EafReferenceError(
            f"EAF reference {reference_id} reports a frequency above 0.5 for only "
            f"{fraction_above_half:.4%} of its {n_variants} variants, so it is minor allele "
            "frequency, not allele-oriented effect allele frequency — correlating against "
            "it would certify a flipped source as correct"
        )
    log.info(
        "EAF reference %s: %d variants read, %d of %d sampled sites present, "
        "%.2f%% above 0.5",
        reference_id, n_variants, len(kept), len(kept if wanted is None else wanted),
        100.0 * fraction_above_half,
    )
    return EafReference(
        reference_id=reference_id,
        checksum=f"sha256:{digest.hexdigest()}",
        n_variants=n_variants,
        fraction_above_half=fraction_above_half,
        eaf=kept,
    )


# ── The check ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class FrequencyCorrelation:
    """The verdict on one pair of aligned frequency arrays."""

    outcome: EafOrientationOutcome
    r: float
    n: int
    note: str = ""


def correlate_frequencies(
    observed: np.ndarray,
    reference: np.ndarray,
    *,
    min_overlap: int = DEFAULT_MIN_OVERLAP,
    min_variance: float = DEFAULT_MIN_VARIANCE,
) -> FrequencyCorrelation:
    """Read a direction from two aligned, A1-oriented frequency arrays.

    The rule itself, on arrays: every gate in order, then the sign of `r`. Split
    out from the dict-shaped `_correlate` above so ancestry assignment
    (`opengwasdb.ancestry.mixture`) applies exactly this rule to the arrays its
    NNLS fit already holds, rather than growing a second, drifting copy of it.
    Callers that hold `{alid: eaf}` want `check_eaf_orientation` instead.
    """
    n = int(observed.size)
    if n < min_overlap:
        return FrequencyCorrelation(
            outcome=EafOrientationOutcome.UNVERIFIED,
            r=float("nan"),
            n=n,
            note=f"only {n} variants overlap the reference, fewer than {min_overlap}",
        )
    var_a, var_b = float(np.var(observed)), float(np.var(reference))
    if var_a < min_variance or var_b < min_variance:
        return FrequencyCorrelation(
            outcome=EafOrientationOutcome.UNVERIFIED,
            r=float("nan"),
            n=n,
            note=(
                f"frequency variance too low to read a direction from "
                f"(analysis {var_a:.5f}, reference {var_b:.5f}, minimum {min_variance})"
            ),
        )
    r = float(np.corrcoef(observed, reference)[0, 1])
    if not np.isfinite(r):
        return FrequencyCorrelation(
            outcome=EafOrientationOutcome.UNVERIFIED,
            r=float("nan"),
            n=n,
            note="correlation is not finite",
        )
    outcome = EafOrientationOutcome.FAILED if r < 0.0 else EafOrientationOutcome.PASSED
    return FrequencyCorrelation(outcome=outcome, r=r, n=n)


def _correlate(
    analysis_id: str,
    observed: Mapping[str, float],
    baseline: Mapping[str, float],
    *,
    min_overlap: int,
    min_variance: float,
) -> OrientationEvidence:
    """One Analysis against one baseline, keyed by ALID."""
    shared = [alid for alid in observed if alid in baseline]
    n = len(shared)
    return _evidence(
        analysis_id,
        np.fromiter((observed[alid] for alid in shared), dtype=np.float64, count=n),
        np.fromiter((baseline[alid] for alid in shared), dtype=np.float64, count=n),
        min_overlap=min_overlap,
        min_variance=min_variance,
    )


def _evidence(
    analysis_id: str,
    observed: np.ndarray,
    baseline: np.ndarray,
    *,
    min_overlap: int,
    min_variance: float,
) -> OrientationEvidence:
    """One Analysis's verdict from its frequencies and its baseline's, aligned."""
    correlation = correlate_frequencies(
        observed, baseline, min_overlap=min_overlap, min_variance=min_variance
    )
    return OrientationEvidence(
        analysis_id=analysis_id,
        outcome=correlation.outcome,
        n_overlap=int(observed.size),
        r=correlation.r,
        note=correlation.note,
    )


@dataclass(frozen=True)
class _ConsensusBaseline:
    """One Analysis's consensus baseline, aligned with its own observations.

    Position `i` of every array is the Analysis's `i`-th observed site, in the
    order its `{alid: eaf}` mapping iterates. `has_baseline` is false where
    fewer than two *other* Analyses report the site; `median` is NaN there and
    must not be read.
    """

    observed: np.ndarray
    median: np.ndarray
    has_baseline: np.ndarray

    def shared(self) -> tuple[np.ndarray, np.ndarray]:
        """`(observed, baseline)` over the sites that have a baseline, in order."""
        return self.observed[self.has_baseline], self.median[self.has_baseline]


def _consensus_baselines(
    observations: Mapping[str, Mapping[str, float]],
) -> dict[str, _ConsensusBaseline]:
    """Per Analysis, the median EAF the *other* Analyses report at each site.

    Leaving the Analysis itself out is what makes the comparison independent:
    an Analysis included in its own baseline pulls that baseline toward itself,
    which is precisely the direction that would hide a flip. Sites where fewer
    than two other Analyses report a frequency are dropped — a "median" of one
    is that one Analysis's opinion, not a consensus.

    Computed only where it can be read — at the sites the Analysis itself
    reported, the only ones `_correlate` ever compared — so it is columnar
    over the observations and bounded by their count, not by Analyses x sites
    (issue #224: OGS-00011 held 300 GiB here, almost all of it unreachable).
    """
    counts = [len(observed) for observed in observations.values()]
    n_obs = sum(counts)
    code: dict[str, int] = {}
    site = np.fromiter(
        (
            code.setdefault(alid, len(code))
            for observed in observations.values()
            for alid in observed
        ),
        dtype=np.int64,
        count=n_obs,
    )
    del code
    value = np.fromiter(
        (v for observed in observations.values() for v in observed.values()),
        dtype=np.float64,
        count=n_obs,
    )
    median, has_baseline = _leave_one_out_medians(site, value)
    del site
    bounds = np.cumsum([0, *counts])
    return {
        analysis_id: _ConsensusBaseline(
            observed=value[lo:hi], median=median[lo:hi], has_baseline=has_baseline[lo:hi]
        )
        for analysis_id, lo, hi in zip(
            observations, bounds[:-1].tolist(), bounds[1:].tolist(), strict=True
        )
    }


def _leave_one_out_medians(
    site: np.ndarray, value: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """For each observation, the median of the *other* values at its site.

    One sort by (site, value) serves every observation at once: removing the
    observation at rank `p` from a site's `n` sorted values leaves `m = n - 1`,
    whose middle ranks `(m - 1) // 2` and `m // 2` sit at the same sorted
    positions below `p` and one further along from it. Exactly `np.median`'s
    arithmetic — the middle value when `m` is odd, `(a + b) / 2` when even, NaN
    if any other value is NaN — so the baseline is bit-identical to computing
    each median from scratch. Returns `(median, has_baseline)` in input order;
    `has_baseline` is `m >= 2`, and `median` is NaN wherever it is false.
    """
    n_obs = site.size
    median = np.full(n_obs, np.nan)
    has_baseline = np.zeros(n_obs, dtype=bool)
    if n_obs == 0:
        return median, has_baseline
    # NaN sorts last within a site, so a site's finite values keep their ranks.
    order = np.lexsort((value, site))
    sorted_site = site[order]
    sorted_value = value[order]
    first = np.empty(n_obs, dtype=bool)
    first[0] = True
    np.not_equal(sorted_site[1:], sorted_site[:-1], out=first[1:])
    starts = np.flatnonzero(first)
    group = np.cumsum(first) - 1
    del first, sorted_site
    sizes = np.diff(np.append(starts, n_obs))
    nan_at_site = np.add.reduceat(np.isnan(sorted_value), starts)

    others = sizes[group] - 1
    keep = others >= 2
    ranks = np.flatnonzero(keep)
    start = starts[group[ranks]]
    m = others[ranks]
    p = ranks - start
    low = (m - 1) // 2
    high = m // 2
    a = sorted_value[start + low + (low >= p)]
    b = sorted_value[start + high + (high >= p)]
    loo = np.where(m % 2 == 1, a, (a + b) / 2)
    others_nan = nan_at_site[group[ranks]] - np.isnan(sorted_value[ranks])
    loo[others_nan > 0] = np.nan

    target = order[ranks]
    median[target] = loo
    has_baseline[target] = True
    return median, has_baseline


def check_eaf_orientation(
    observations: Mapping[str, Mapping[str, float]],
    *,
    reference: EafReference | None = None,
    n_sites: int = 0,
    min_overlap: int = DEFAULT_MIN_OVERLAP,
    min_variance: float = DEFAULT_MIN_VARIANCE,
    panel_frequencies: Collection[str] = (),
    panel_stores: Collection[str] | None = None,
) -> EafOrientationReport:
    """Correlate each Analysis's A1-oriented EAF against the best baseline there is.

    `observations` maps analysis id to `{alid: A1-oriented eaf}` — the same
    orientation the store holds, so what is checked is what will be read back.

    With a `reference`, every Analysis is correlated against it. Without one,
    and with at least `MIN_CONSENSUS_ANALYSES` Analyses carrying EAF, each is
    correlated against the consensus of the others; that can establish that
    Analyses disagree but not which is right, which is why the caller fails such
    a build rather than dropping an Analysis. With neither, every Analysis is
    `unverified` — recorded and warned about, never silently `passed`.

    `panel_frequencies` names the Analyses whose frequencies are the LD panel's
    (`eaf_source = reference_panel`, ADR 0123). Each is `unverified`, against a
    reference or not, and is left out of the consensus and of the count a consensus
    needs: the panel's frequencies agree with any panel of their ancestry, and with
    each other, whatever the study's effect direction. A caller that need not collect
    their observations names those that store a frequency in ``panel_stores`` (default:
    those with an observation).
    """
    panel = frozenset(panel_frequencies) & observations.keys()
    if panel:
        report = check_eaf_orientation(
            {a: o for a, o in observations.items() if a not in panel},
            reference=reference, n_sites=n_sites, min_overlap=min_overlap,
            min_variance=min_variance,
        )
        checked = {e.analysis_id: e for e in report.evidence}
        evidence = tuple(
            _panel_evidence(a, stores_eaf=bool(o) if panel_stores is None else a in panel_stores)
            if a in panel else checked[a]
            for a, o in observations.items()
        )
        return replace(report, evidence=evidence)
    with_eaf = {a: o for a, o in observations.items() if o}
    order = list(observations)

    if reference is not None:
        evidence = tuple(
            _correlate(
                analysis_id,
                with_eaf[analysis_id],
                reference.eaf,
                min_overlap=min_overlap,
                min_variance=min_variance,
            )
            if analysis_id in with_eaf
            else _no_eaf(analysis_id)
            for analysis_id in order
        )
        return EafOrientationReport(
            method=EafOrientationMethod.REFERENCE_PANEL,
            evidence=evidence,
            reference_id=reference.reference_id,
            reference_checksum=reference.checksum,
            n_reference_variants=reference.n_variants,
            n_sites=n_sites,
            min_overlap=min_overlap,
            min_variance=min_variance,
        )

    if len(with_eaf) >= MIN_CONSENSUS_ANALYSES:
        baselines = _consensus_baselines(with_eaf)
        evidence = tuple(
            _evidence(
                analysis_id,
                *baselines[analysis_id].shared(),
                min_overlap=min_overlap,
                min_variance=min_variance,
            )
            if analysis_id in with_eaf
            else _no_eaf(analysis_id)
            for analysis_id in order
        )
        return EafOrientationReport(
            method=EafOrientationMethod.CONSENSUS,
            evidence=evidence,
            reference_id=f"consensus:{len(with_eaf)}-analyses",
            n_sites=n_sites,
            min_overlap=min_overlap,
            min_variance=min_variance,
        )

    note = (
        "no EAF reference supplied"
        if not with_eaf
        else (
            f"no EAF reference supplied, and {len(with_eaf)} analyses carry EAF -- "
            f"fewer than the {MIN_CONSENSUS_ANALYSES} a consensus needs"
        )
    )
    evidence = tuple(
        _no_eaf(analysis_id)
        if analysis_id not in with_eaf
        else OrientationEvidence(
            analysis_id=analysis_id,
            outcome=EafOrientationOutcome.UNVERIFIED,
            n_overlap=0,
            r=float("nan"),
            note=note,
        )
        for analysis_id in order
    )
    return EafOrientationReport(
        method=EafOrientationMethod.NONE,
        evidence=evidence,
        n_sites=n_sites,
        min_overlap=min_overlap,
        min_variance=min_variance,
    )


def _panel_evidence(analysis_id: str, *, stores_eaf: bool) -> OrientationEvidence:
    """An Analysis whose frequencies are the LD panel's is never correlated with anything.

    `unverified`, and marked as such so that it is reported apart from an Analysis
    whose own frequencies the check could not verify (ADR 0123).
    """
    return OrientationEvidence(
        analysis_id=analysis_id,
        outcome=EafOrientationOutcome.UNVERIFIED,
        n_overlap=0,
        r=float("nan"),
        note=(
            "its frequencies are the LD panel's (eaf_source=reference_panel), which agree "
            "with any panel of its ancestry by construction, so they cannot show its effect "
            "direction"
        ),
        stores_eaf=stores_eaf,
        panel_frequencies=True,
    )


def panel_frequency_ids(analyses: Iterable[Analysis]) -> frozenset[str]:
    """The Analyses whose `eaf_source` says their frequencies are the LD panel's."""
    return frozenset(
        a.analysis_id for a in analyses if a.eaf_source == EafSource.REFERENCE_PANEL.value
    )


def _no_eaf(analysis_id: str) -> OrientationEvidence:
    """An Analysis whose source reported no frequency has nothing to orient.

    `unverified` rather than `passed`: there is no wrong column here, but
    neither is there a checked one, and the two must not read alike.
    """
    return OrientationEvidence(
        analysis_id=analysis_id,
        outcome=EafOrientationOutcome.UNVERIFIED,
        n_overlap=0,
        r=float("nan"),
        note="this analysis stores no EAF, so there is no orientation to check",
        stores_eaf=False,
    )


def enforce_eaf_orientation(
    report: EafOrientationReport, *, allow_unverified: bool = False
) -> None:
    """Fail the build on a flipped Analysis, and on an unverifiable one that
    the operator did not say to accept.

    A `failed` outcome always raises, whichever baseline produced it: against a
    panel it names a flipped source, and against the consensus it says the
    Analyses in this build contradict each other, which consensus cannot
    adjudicate.

    An `unverified` outcome raises only when a reference was actually supplied
    — asking for verification and silently not getting it is the failure mode
    this whole module exists to close. Set `allow_unverified` to accept it
    deliberately; the builders record that choice in provenance, so the store
    says an operator overrode the check rather than saying nothing. A build
    with no reference at all is unverified by construction: it warns and
    records, since demanding a panel from every Dense/Ragged build would be a
    different decision than this issue makes.
    """
    failures = report.failures
    if failures:
        detail = "; ".join(
            f"{e.analysis_id}: r = {e.r:+.4f} over {e.n_overlap} variants" for e in failures
        )
        against = (
            "the reference panel"
            if report.method is EafOrientationMethod.REFERENCE_PANEL
            else "the consensus of the other analyses in this build"
        )
        adjudication = (
            ""
            if report.method is EafOrientationMethod.REFERENCE_PANEL
            else " -- a consensus can establish that the analyses disagree but not which is "
            "right, so this build cannot be completed by dropping an Analysis"
        )
        raise EafOrientationError(
            f"effect allele frequency is anti-correlated with {against}, so it is reported "
            f"against the other allele ({detail}){adjudication}. Reference: "
            f"{report.reference_id or 'none'}"
        )

    for evidence in report.panel_frequencies:
        log.info(
            "EAF orientation not checked for analysis %s: %s", evidence.analysis_id,
            evidence.note,
        )
    unverified = report.unverified
    for evidence in unverified:
        log.warning(
            "EAF orientation unverified for analysis %s: %s", evidence.analysis_id, evidence.note
        )
    if unverified and report.method is EafOrientationMethod.REFERENCE_PANEL:
        if not allow_unverified:
            detail = "; ".join(f"{e.analysis_id}: {e.note}" for e in unverified)
            raise EafOrientationError(
                "an EAF reference was supplied but these analyses could not be verified "
                f"against it ({detail}). Pass allow_unverified to accept that deliberately "
                "-- it is recorded in the store's provenance"
            )
        log.warning(
            "Accepting %d unverified analyses because allow_unverified was set", len(unverified)
        )


def alt_reference(reference: EafReference, cpras: Iterable[str]) -> EafReference:
    """``reference``'s A1 frequencies, by ALID, as ALT frequencies by CPRA (spec §9.1).

    A 0.4.0 release's frequencies are ALT-oriented, and so is its check: it correlates
    them, unconverted, with the reference's frequency of each CPRA's ALT. The Reference
    EAF tables stay 0.3-keyed until the panels are CPRA (#517's completion slice), so each
    CPRA is found by its ALID (`cpra.panel_view`) and its A1 frequency complemented where
    A1 is REF. A CPRA the reference lacks has no entry."""
    # On use: `opengwasdb.readers` loads pandas, which no query may (#450), and a query
    # imports this module for its evidence types.
    from opengwasdb.readers.orientation import a1_frequencies

    held = [(cpra, *panel_view(cpra)) for cpra in cpras]
    held = [(cpra, alid, ref_is_a1) for cpra, alid, ref_is_a1 in held if alid in reference.eaf]
    a1 = np.fromiter((reference.eaf[alid] for _, alid, _ in held), np.float64, len(held))
    ref_is_a1 = np.fromiter((flag for *_, flag in held), bool, len(held))
    alt = a1_frequencies(ref_is_a1, a1)
    return replace(reference, eaf=dict(zip((c for c, *_ in held), alt.tolist(), strict=True)))


def load_check_reference(
    path: str | Path | EafReference,
    sites: Sequence[str],
    *,
    ancestry: str | None,
    keys_are_cpras: bool = False,
) -> EafReference:
    """The reference EAFs a check compares ``sites`` with: by ALID, its A1 frequencies; by
    CPRA (``keys_are_cpras``, a 0.4.0 build's), each CPRA's ALT frequency
    (`alt_reference`, spec §9.1). ``path`` is the reference, or one read already."""
    alids = sorted({panel_view(cpra)[0] for cpra in sites}) if keys_are_cpras else sites
    if isinstance(path, EafReference):
        reference = replace(path, eaf={a: path.eaf[a] for a in alids if a in path.eaf})
    else:
        reference = load_eaf_reference(path, alids, ancestry=ancestry)
    return alt_reference(reference, sites) if keys_are_cpras else reference


def verify_eaf_orientation(
    observations: Mapping[str, Mapping[str, float]],
    *,
    eaf_reference: str | Path | None = None,
    eaf_reference_ancestry: str | None = None,
    allow_unverified: bool = False,
    min_overlap: int = DEFAULT_MIN_OVERLAP,
    min_variance: float = DEFAULT_MIN_VARIANCE,
    keys_are_cpras: bool = False,
    panel_frequencies: Collection[str] = (),
) -> EafOrientationReport:
    """Load the reference, run the check, and stop the build if it does not pass.

    The single entry point every builder uses, so Dense, Hybrid and Ragged
    cannot drift into checking different things or reporting them differently.
    `observations` is already sampled per Analysis (`sample_column`, or the
    caller's own selection where it holds ALIDs directly); the reference is
    loaded only at the sites those samples actually name, which is what keeps
    a nine-million-variant panel down to a dict of the size of the sample.

    ``keys_are_cpras``, a 0.4.0 build's, says the observations are ALT frequencies by
    CPRA: they are checked as they are, against each other and against the reference's
    ALT frequencies (`alt_reference`), never turned to A1 first (spec §9.1).

    ``panel_frequencies`` names the Analyses whose frequencies are the LD panel's
    (`check_eaf_orientation`); the reference is not loaded at their sites.
    """
    panel = frozenset(panel_frequencies)
    sites = sorted({
        key for analysis_id, observed in observations.items() if analysis_id not in panel
        for key in observed
    })
    reference = (
        None
        if eaf_reference is None
        else load_check_reference(
            eaf_reference, sites, ancestry=eaf_reference_ancestry, keys_are_cpras=keys_are_cpras
        )
    )
    with log_phase(log, "EAF orientation verification"):
        report = check_eaf_orientation(
            observations,
            reference=reference,
            n_sites=len(sites),
            min_overlap=min_overlap,
            min_variance=min_variance,
            panel_frequencies=panel,
        )
        enforce_eaf_orientation(report, allow_unverified=allow_unverified)
    return report


def apply_orientation_evidence(
    analyses: Sequence[Analysis], report: EafOrientationReport
) -> list[Analysis]:
    """Stamp each Analysis's `analyses.tsv` orientation columns from the report.

    Matched by `analysis_id`, not position: the report is built from whatever
    the builder had EAF for, which need not be in analysis order. An Analysis
    the report says nothing about keeps its columns blank rather than being
    given an outcome nobody measured.
    """
    by_id = {e.analysis_id: e for e in report.evidence}
    stamped: list[Analysis] = []
    for analysis in analyses:
        evidence = by_id.get(analysis.analysis_id)
        if evidence is None:
            stamped.append(analysis)
            continue
        stamped.append(
            replace(
                analysis,
                eaf_orientation=evidence.outcome.value,
                eaf_orientation_r=("" if not np.isfinite(evidence.r) else f"{evidence.r:.6f}"),
                eaf_orientation_n=str(evidence.n_overlap),
            )
        )
    return stamped
