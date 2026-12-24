"""The per-LD-block Reference Completion runner.

``run_block`` owns the whole per-block task dense and ragged completion each
used to implement separately: load the block, load its eigendecomposition
(with the standard "cannot load -- write an empty checkpoint" failure path),
derive the block's canonical ALIDs/EAF/positions, run every assigned
Analysis's imputation through ``complete_block_for_analysis`` (including the
None-ALID bookkeeping), and assemble the block's ``completion_quality`` rows
and fills. The one thing that genuinely differs by layout -- how to read an
Analysis's observed z/se at this block's positions, and which Analyses are
even assigned to this block -- is a caller-supplied ``make_reader`` seam:
dense's reader is a matrix column slice from an already-opened source zarr
group; ragged's is a per-Analysis CSR lookup built into a dict. *Where the
imputed z/se get written back* stays with each caller's own Phase 3 (dense
band-writes into a zarr matrix; ragged assembles a CSR row), since that's a
storage-shape difference this module has no need to know about.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Literal

import numpy as np

from opengwasdb.admission.cells import admissible
from opengwasdb.build.phenotype_sd import usable_sample_sizes
from opengwasdb.completion.checkpoint import (
    BLOCK_FILL_DTYPE,
    BLOCK_SKIP_DTYPE,
    SCORING_METHODS,
    BlockCompletionResult,
    OwnedFrequencies,
    QualityRow,
)
from opengwasdb.completion.elastic_net import shared_fits
from opengwasdb.completion.impute import impute_z_block, min_observed_points, scalar_n_se
from opengwasdb.completion.ld_panel import (
    BlockPlacement,
    LDBlock,
    OpenedPanel,
    PanelSampleCounts,
    load_block,
    load_ld_eigenvectors,
)
from opengwasdb.completion.ld_panel import snp_position as _snp_position
from opengwasdb.completion.precision import imputed_se, se_scale_s
from opengwasdb.completion.r2_score import (
    ReferenceSampleSizes,
    ScoreBasis,
    predicted_r2,
    reference_sample_sizes,
    score_basis,
)
from opengwasdb.encoding.r2_pred import R2_NONE, encode_r2
from opengwasdb.ld.format.cpra_panel import CpraPanelError
from opengwasdb.model.analyses import Analysis
from opengwasdb.model.ld_panel_files import PanelInputChanged, PanelInputUnavailable
from opengwasdb.store.observed_maf_floor import ObservedMafFloors, below_floor, panel_maf

log = logging.getLogger(__name__)

# The completion method recorded in a completed release's manifest
# (provenance["completion"]["method"]). Both layouts now run the identical
# elastic-net-on-eigenvectors kernel below, including the region z-cap QC, so
# they share one method string rather than recording two that imply a
# difference which no longer exists.
COMPLETION_METHOD = "elastic_net_eigenvectors_v2_regioncap"

# Region-based imputation z-cap (QC): an imputed |z| may not exceed the largest
# observed |z| within +/- this many bp of it (same LD block). Caps spurious
# large imputed z-scores from LD extrapolation. See pleiodb.
REGION_CAP_BP = 1_000_000

# One-dimensional prepared fills, in ascending local block index. Float64 keeps
# the kernel values exact until the checkpoint's established float32 cast.
# ``r2_code`` is the fill's r2_pred code (`opengwasdb.encoding.r2_pred`, ADR 0116).
PREPARED_FILL_DTYPE = np.dtype(
    [("local_index", np.int64), ("z", np.float64), ("se", np.float64), ("r2_code", np.uint8)]
)


@dataclass(frozen=True)
class BlockAnalysisResult:
    """Result of completing one LD block for one Analysis.

    ``pearson_r`` is ``None`` when imputation was never attempted (fewer than
    two observed positions in the block) and a float (possibly NaN) once it
    was -- the same three-way distinction the ``completion_quality`` table
    records. ``fills`` holds only positions actually filled, as
    a 1-D ``PREPARED_FILL_DTYPE`` array (int64 local index, float64 z/se,
    uint8 r2_pred code) --
    the position's index into the block's
    own SNP list, not a store-wide variant index, since that mapping is the
    caller's responsibility (dense resolves it against the union axis by
    ALID; ragged resolves it the same way). ``n_missing`` is the count of
    block positions still unfilled after this call (the full block-missing
    count when nothing could be imputed). ``below_floor`` is the block positions
    a 0.4.0 completion skipped as rarer in the panel than the Analysis's observed
    MAF floor (`store.observed_maf_floor`): neither filled nor missing, and
    none in a 0.3 completion.
    """

    pearson_r: float | None
    fills: np.ndarray
    n_missing: int
    below_floor: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    #: Whether its fills were scored (`_scored_fills`), which `completion_quality` records.
    scored: bool = False


def _region_capped_array(
    z: np.ndarray, positions: np.ndarray, observed_positions: np.ndarray,
    observed_absz: np.ndarray, window_bp: int,
) -> np.ndarray:
    """Exact scalar region caps with range maxima over power-of-two spans.

    Two overlapping spans cover each inclusive window. Max only selects an
    existing observed value, so changing the reduction order changes no bits.
    Empty windows leave z untouched, including its sign when z is zero.
    """
    lo = np.searchsorted(observed_positions, positions - window_bp, side="left")
    hi = np.searchsorted(observed_positions, positions + window_bp, side="right")
    widths = hi - lo
    caps = np.full(len(z), np.inf)
    maxima = observed_absz
    span = 1
    while span <= len(observed_absz):
        use = (widths >= span) & (widths < 2 * span)
        caps[use] = np.maximum(maxima[lo[use]], maxima[hi[use] - span])
        if 2 * span > len(observed_absz):
            break
        maxima = np.maximum(maxima[:-span], maxima[span:])
        span *= 2
    return np.where(np.abs(z) <= caps, z, np.copysign(caps, z))


@dataclass(frozen=True)
class FillScoring:
    """What a 0.4.0 completion scores one Analysis's fills in one block with: the
    Analysis's reference N (its largest stored N, or its recorded ``sample_size`` where it
    keeps none; ruling 2, #587), the block's
    score basis (`opengwasdb.completion.r2_score`), and the Analysis's observed MAF
    floor, below which a target gets no fill (`store.observed_maf_floor`, #565)."""

    reference_n: float
    basis: ScoreBasis
    observed_maf_floor: float


@dataclass(frozen=True)
class BlockScoring:
    """What a 0.4.0 completion's block task scores its fills with: each assigned
    Analysis's reference N by ``analysis_index`` (`ReferenceSampleSizes`) and the block's
    panel sample count (`PanelSampleCounts`)."""

    reference_n: ReferenceSampleSizes
    panel_n: int
    floors: ObservedMafFloors

    def of(self, analysis: int, basis: ScoreBasis) -> FillScoring:
        """``analysis``'s scoring in this block, which it has fills to fit in: refused, by
        name, where it records no reference N (`ReferenceSampleSizes.of`) or has no observed
        MAF floor (`ObservedMafFloors.of`)."""
        if analysis not in self.reference_n:
            raise AssertionError(
                f"Analysis {analysis} was assigned a block but given no reference N"
            )
        return FillScoring(
            self.reference_n.of(analysis), basis, self.floors.of(analysis)
        )

    def known(self, analysis: int) -> bool:
        """Whether ``analysis`` has everything its fills are scored and floored by."""
        return self.reference_n.known(analysis) and self.floors.known(analysis)


@dataclass(frozen=True)
class ScoringPlan:
    """A 0.4.0 completion's scoring inputs, read once, before any block runs: each
    Analysis to be completed's reference N (`ReferenceSampleSizes`: refused by name once
    an Analysis without one has fills to fit) and observed MAF floor (`ObservedMafFloors`,
    refused the same way), and the panel's per-block sample counts, from the manifest its
    gate verified (refused per block where it records none)."""

    reference_n: ReferenceSampleSizes
    counts: PanelSampleCounts
    floors: ObservedMafFloors

    @classmethod
    def read(
        cls, analyses: Iterable[tuple[int, Analysis]], panel: OpenedPanel | None,
        floors: ObservedMafFloors, largest: Mapping[int, float],
    ) -> ScoringPlan:
        """``analyses`` are the ``(analysis_index, Analysis)`` that would receive fills;
        ``panel`` is the inventory the gate verified (None: a panel it holds none of);
        ``floors`` every Analysis's, from its layout's observed frequencies; ``largest``
        the largest N each Analysis that keeps per-variant N stores, its reference N (#587),
        over every component of the release."""
        to_complete = list(analyses)
        return cls(
            reference_sample_sizes(to_complete, largest), PanelSampleCounts.of_panel(panel),
            floors.subset(index for index, _ in to_complete),
        )

    def block(self, block_id: str, analyses: Iterable[int] | None = None) -> BlockScoring:
        """The block task's scoring: the block's panel sample count, refused where the
        panel's manifest has none, and the reference N of ``analyses`` (every one by default)."""
        if analyses is None:
            reference_n, floors = self.reference_n, self.floors
        else:
            assigned = list(analyses)
            reference_n = self.reference_n.subset(assigned)
            floors = self.floors.subset(assigned)
        return BlockScoring(reference_n, self.counts.of(block_id), floors)


def complete_block_for_analysis(
    z_dense: np.ndarray,
    se_dense: np.ndarray,
    eaf: np.ndarray,
    positions: np.ndarray,
    eigenvectors: np.ndarray,
    eigenvalues: np.ndarray,
    *,
    min_cor: float,
    region_cap_bp: int | None = REGION_CAP_BP,
    scoring: FillScoring | None = None,
    n_dense: np.ndarray | None = None,
) -> BlockAnalysisResult:
    """Impute one Analysis's missing positions within one LD block.

    ``z_dense`` and ``se_dense`` are NaN where the Analysis is not observed (they share
    one missingness pattern, a validated store invariant); ``eaf`` is the panel's,
    ``positions`` each row's, for the region z-cap (``region_cap_bp``, or None for
    none); ``min_cor`` is the fit's gate (`impute_z_block`). All are per block row.

    Without ``scoring`` (a 0.3 completion) the fit is on the observed Z, each fill's
    SE is the scalar-N model's and every fill carries `R2_NONE` (`_unscored_fills`).
    With it (0.4.0, epic #556 ruling 3) the fit is on the reference-N scale and every
    fill is scored (`_scored_fills`); ``n_dense`` is then each row's source N (NaN
    where it is not observed), or None where the source has none. A 0.4.0 completion
    skips each target whose panel MAF is below the Analysis's observed MAF floor (#565):
    the fit is the same, and the target is neither filled nor missing (``below_floor``).
    """
    observed = _Observed(
        z_dense, se_dense, eaf, positions,
        None if scoring is None else below_floor(eaf, scoring.observed_maf_floor),
    )
    if len(observed.tags) < 2:
        return _no_fills(None, observed)
    if scoring is None:
        if n_dense is not None:
            raise ValueError(
                "a per-tag N is fitted only on the reference-N scale, which scores fills"
            )
        fit = impute_z_block(z_dense, eigenvectors, eigenvalues, min_cor=min_cor)
        return _unscored_fills(observed, fit, region_cap_bp)
    scale = _ReferenceScale.of(observed, scoring.reference_n, n_dense)
    fit = impute_z_block(
        scale.z, eigenvectors, eigenvalues, min_cor=min_cor, sample_weight=scale.weights
    )
    return _scored_fills(observed, scale, fit, scoring, region_cap_bp)


@dataclass(frozen=True)
class _Observed:
    """One Analysis's statistics at one block's rows, the panel's EAF and positions, and
    the rows rarer in the panel than its observed MAF floor (None: a 0.3 completion). The
    tags are every observed row; the candidates every other row not below the floor."""

    z: np.ndarray
    se: np.ndarray
    eaf: np.ndarray
    positions: np.ndarray
    rare: np.ndarray | None = None

    @property
    def mask(self) -> np.ndarray:
        observed: np.ndarray = np.isfinite(self.z)
        return observed

    @property
    def tags(self) -> np.ndarray:
        return np.flatnonzero(self.mask)

    @property
    def candidates(self) -> np.ndarray:
        if self.rare is None:
            return np.flatnonzero(~self.mask)
        return np.flatnonzero(~self.mask & ~self.rare)

    @property
    def below_floor(self) -> np.ndarray:
        """The targets the floor skips: unobserved rows below it."""
        if self.rare is None:
            return np.empty(0, dtype=np.int64)
        return np.flatnonzero(~self.mask & self.rare).astype(np.int64)

    def capped(
        self, z: np.ndarray, rows: np.ndarray, observed_z: np.ndarray, window: int | None
    ) -> np.ndarray:
        """``z`` at ``rows`` under the region cap of the observed ``observed_z``."""
        if window is None:
            return z
        tags = self.tags
        order = np.argsort(self.positions[tags])
        return _region_capped_array(
            z, self.positions[rows], self.positions[tags][order],
            np.abs(observed_z[tags])[order], window,
        )


def _no_fills(pearson_r: float | None, observed: _Observed) -> BlockAnalysisResult:
    return BlockAnalysisResult(
        pearson_r, np.empty(0, dtype=PREPARED_FILL_DTYPE), len(observed.candidates),
        observed.below_floor,
    )


def _unscored_fills(
    observed: _Observed, fit: tuple[np.ndarray | None, float], region_cap_bp: int | None
) -> BlockAnalysisResult:
    """A 0.3 Analysis's fills: the fit's z, the scalar-N model's SE, no score."""
    z_imp_arr, corr = fit
    if z_imp_arr is None:
        return _no_fills(float(corr) if np.isfinite(corr) else None, observed)
    obs_mask = observed.mask
    se_all = scalar_n_se(observed.se[obs_mask], observed.eaf[obs_mask], observed.eaf)

    candidates = observed.candidates
    candidates = candidates[admissible(z_imp_arr[candidates], se_all[candidates])]
    fills = np.empty(len(candidates), dtype=PREPARED_FILL_DTYPE)
    fills["local_index"] = candidates
    fills["z"] = observed.capped(z_imp_arr[candidates], candidates, observed.z, region_cap_bp)
    fills["se"] = se_all[candidates]
    # A 0.3 completion's fill carries no score (R2_NONE): 0.3.x keeps `imputed`
    # (ruling 6). A 0.4.0 completion scores every fill (`_scored_fills`), and its
    # writers refuse a 255 fill: Z and SE present with no score read as observed.
    fills["r2_code"] = R2_NONE
    return BlockAnalysisResult(
        pearson_r=float(corr), fills=fills,
        n_missing=len(observed.candidates) - len(fills),
    )


@dataclass(frozen=True)
class _ReferenceScale:
    """The tags on the reference-N scale: each tag's N (the reference N where the
    source has none), ``z~ = z sqrt(N_ref / n)`` per block row, and the elastic net's
    weights ``a = min(1, n / N_ref)`` (None without a source N, when ``z~`` is the
    observed array itself). The SE side, ``se~ = se sqrt(n / N_ref)``, enters only
    through ``s`` (`se_scale_s` of the observed SE and ``n``), which is
    ``sqrt(N_ref)`` times the median of ``se~ sqrt(2pq)``."""

    reference_n: float
    n: float | np.ndarray
    z: np.ndarray
    weights: np.ndarray | None

    @classmethod
    def of(
        cls, observed: _Observed, reference_n: float, n_dense: np.ndarray | None
    ) -> _ReferenceScale:
        if n_dense is None:
            return cls(reference_n, reference_n, observed.z, None)
        tags = observed.tags
        n = np.asarray(n_dense, dtype=np.float64)[tags]
        bad = ~usable_sample_sizes(n)
        if bad.any():
            raise ValueError(
                f"observed block position {int(tags[bad][0])} has source N "
                f"{float(n[bad][0])!r}: a tag fitted on the reference-N scale needs a "
                "finite, positive N"
            )
        z = np.full_like(observed.z, np.nan)
        z[tags] = observed.z[tags] * np.sqrt(reference_n / n)
        weights = np.zeros(len(observed.z))
        weights[tags] = np.minimum(1.0, n / reference_n)
        return cls(reference_n, n, z, weights)


def _scored_fills(
    observed: _Observed, scale: _ReferenceScale, fit: tuple[np.ndarray | None, float],
    scoring: FillScoring, region_cap_bp: int | None,
) -> BlockAnalysisResult:
    """A 0.4.0 Analysis's fills in one block (epic #556, ruling 3).

    The fit was on ``z~`` (`_ReferenceScale`): without a source N that is ``z``, fitted
    unweighted, so the fit's output is the 0.3 fit's, bit for bit. The region cap runs
    on ``z~`` as it ran on ``z``. Then each fill has

    - ``beta = z~_imp * s / sqrt(2pq * N_ref)``, the imputed beta at the reference N;
    - ``code = encode_r2(r2)``, its score from the same tags and weights;
    - ``SE = imputed_se(s, p, N_ref, code)``, from the decoded code; and
    - ``Z = beta / SE``,

    with one ``s`` for beta and SE, `se_scale_s` of the tags' observed SE and N.

    A fill whose code is 0, or whose Z or SE is not a stored value, is dropped, so
    every fill this returns carries a score, never `R2_NONE`.
    """
    z_imp, corr = fit
    if z_imp is None:
        return _no_fills(float(corr) if np.isfinite(corr) else None, observed)
    tags, candidates, eaf = observed.tags, observed.candidates, observed.eaf
    z_tilde = observed.capped(z_imp[candidates], candidates, scale.z, region_cap_bp)
    s = se_scale_s(observed.se[tags], eaf[tags], scale.n)
    p = eaf[candidates]
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = z_tilde * s / np.sqrt(2.0 * p * (1.0 - p) * scale.reference_n)

    codes = np.zeros(len(candidates), dtype=np.uint8)
    scored = np.isfinite(beta)
    if scored.any():
        weights = None if scale.weights is None else scale.weights[tags]
        codes[scored] = encode_r2(predicted_r2(scoring.basis, tags, candidates[scored], weights))
    se = imputed_se(s, eaf[candidates], scale.reference_n, codes)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = beta / se
    keep = (codes > 0) & admissible(z, se)

    fills = np.empty(int(keep.sum()), dtype=PREPARED_FILL_DTYPE)
    fills["local_index"] = candidates[keep]
    fills["z"] = z[keep]
    fills["se"] = se[keep]
    fills["r2_code"] = codes[keep]
    return BlockAnalysisResult(
        pearson_r=float(corr), fills=fills, n_missing=len(candidates) - len(fills),
        below_floor=observed.below_floor, scored=True,
    )


def panel_positions(block: LDBlock) -> np.ndarray:
    """Each of a block's panel variants' positions, in block order: the positions
    `run_block` fits and caps by, and Ragged completion bounds to an Analysis's
    regions (`completion.regions.inside`)."""
    return np.array([_snp_position(s) for s in block.snp_ids], dtype=np.int64)


# An Analysis's observed z/se at one block's positions, as dense NaN-filled
# arrays aligned with the block's own SNP order -- the seam ``run_block``
# hands each layout to supply its own way of reading that. A 0.4.0 Ragged
# source with an `n` plane adds each row's N, the kernel's ``n_dense``
# (`complete_block_for_analysis`); every other reader returns the pair.
ObservedRead = tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]
ObservedReader = Callable[[int], ObservedRead]

# (block, canonical_alids) -> (the Analysis indices assigned to this block,
# a reader for each one's observed z/se). Built once per block, not once per
# Analysis, since opening the source is the expensive part.
BlockReaderFactory = Callable[[LDBlock, list[str | None]], "tuple[Iterable[int], ObservedReader]"]


def read_as_planned(planned: BlockPlacement, make_reader: BlockReaderFactory) -> BlockReaderFactory:
    """``make_reader``, once the block a worker has read names its rows as the
    read the completion was planned from did (`BlockPlacement.require`)."""

    def checked(
        block: LDBlock, canonical_alids: list[str | None]
    ) -> tuple[Iterable[int], ObservedReader]:
        planned.require(block)
        return make_reader(block, canonical_alids)

    return checked


# The canonical ALIDs a block leaves to the block that follows it, for one
# Analysis (`completion.ld_panel.shared_endpoints`).
CededAlids = Callable[[int], "frozenset[str]"]

# (Analysis, the block's positions in block order) -> a mask of the rows outside
# every region the Analysis is completed in (Ragged, issue #430). By position, so
# it leaves out a row no ALID names as well as a variant.
OutsideRegions = Callable[[int, np.ndarray], np.ndarray]


def run_block(
    tsv_path: str | Path,
    thresh: float,
    min_cor: float,
    region_cap_bp: int | None,
    make_reader: BlockReaderFactory,
    ceded: CededAlids | None = None,
    outside: OutsideRegions | None = None,
    *,
    prepared: LDBlock | None = None,
    scoring: BlockScoring | None = None,
    panel: OpenedPanel | None = None,
    skips: SkipRecord = "positions",
    max_components: int | None = None,
) -> BlockCompletionResult | None:
    """Complete one LD block for every Analysis its caller assigns to it.

    ``scoring`` (0.4.0 only) fits each Analysis on the reference-N scale and scores
    every fill (`complete_block_for_analysis`); without it the 0.3 fit is unchanged.

    Dense 0.4.0 completion supplies ``prepared``, the block the planner keyed
    by CPRA. The legacy path reads and keys the block by ALID here, with ``panel``, the
    inventory the gate verified, which a CPRA-native block loads only with (`load_block`).

    Returns ``None`` when the block itself cannot be loaded (caller writes no
    checkpoint in that case -- there is nothing to record). When the block's
    eigendecomposition cannot be loaded, returns an empty result (still
    checkpoint-worthy, so a later run doesn't keep retrying an unreadable
    block).

    ``ceded`` names, per Analysis, the variants at this block's end the block starting
    there owns (ADR 0072); ``outside`` marks its rows outside its regions (#430). The
    block fits both but fills and counts neither, so a ceded cell is counted once.

    ``skips`` is how a 0.4.0 result records the targets it skipped below an Analysis's
    observed MAF floor (#565), beside each row's count: ``"cells"``, each skipped
    (Analysis, position) it owns (Ragged, whose Analyses each own other positions); or
    ``"positions"``, the panel MAF the gate judged at each position every Analysis owns
    (Dense, whose Analyses all own the same positions, and whose skipped cells are too
    many to list).

    ``max_components`` caps the eigenvectors the fit keeps (`CompletionOptions`).
    """
    block = load_block(tsv_path, panel=panel) if prepared is None else prepared
    if block is None:
        return None

    try:
        eigenvalues, eigenvectors = _capped_eigensystem(block, thresh, max_components)
    except (PanelInputChanged, PanelInputUnavailable, CpraPanelError):
        raise
    except Exception as exc:  # noqa: BLE001
        log.warning("Block %s: cannot load eigenvectors (%s) — skipping", block.block_id, exc)
        return _unloaded(block.block_id, None if scoring is None else skips)

    return _complete_loaded_block(
        block, eigenvalues, eigenvectors, min_cor, region_cap_bp, make_reader, ceded, outside,
        scoring, None if scoring is None else skips,
    )


def _capped_eigensystem(
    block: LDBlock, thresh: float, max_components: int | None
) -> tuple[np.ndarray, np.ndarray]:
    """The block's eigensystem at ``thresh``, keeping at most ``max_components`` of it."""
    eigenvalues, eigenvectors = load_ld_eigenvectors(block, thresh)
    if max_components is None:
        return eigenvalues, eigenvectors
    return eigenvalues[:max_components], eigenvectors[:, :max_components]


def _complete_loaded_block(
    block: LDBlock,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    min_cor: float,
    region_cap_bp: int | None,
    make_reader: BlockReaderFactory,
    ceded: CededAlids | None,
    outside: OutsideRegions | None,
    scoring: BlockScoring | None = None,
    skips: SkipRecord | None = None,
) -> BlockCompletionResult:
    """Prepare and own each assigned Analysis's fills on the loaded panel axis, and, for a
    0.4.0 completion (``skips``), its targets below the floor as `run_block` describes."""
    # Each block variant's key (None where it names none): its ALID for a 0.3
    # source, its CPRA for a 0.4.0 one (`ld_panel.load_block`'s genome). The LD
    # eigenvectors are indexed by block position, so every block SNP keeps its
    # slot even when unmatched. A panel codes its LD and EAF on each row's EA,
    # and the Store signs a statistic for its key's A1 (0.3) or ALT (0.4.0), so
    # a row flipped by its key -- a 0.3 panel deletion, spelt reference first
    # (ADR 0079), or a 0.4.0 row whose EA is its REF (#462) -- is re-signed.
    canonical_alids = block.alids
    eigenvectors = block.oriented_eigenvectors(eigenvectors)
    eaf = block.eaf_for_a1()
    positions = panel_positions(block)

    analysis_indices, read_observed = make_reader(block, canonical_alids)
    # Scored on the components the fit keeps (#579), its rows signed as the fit's are.
    basis = None if scoring is None else score_basis(eigenvalues, eigenvectors, scoring.panel_n)
    scored = None if scoring is None or basis is None else (scoring, basis)

    named = np.array([alid is not None for alid in canonical_alids], dtype=bool)
    left_alone = _left_alone(canonical_alids, positions, ceded, outside)
    fit = partial(
        complete_block_for_analysis, eaf=eaf, positions=positions, eigenvectors=eigenvectors,
        eigenvalues=eigenvalues, min_cor=min_cor, region_cap_bp=region_cap_bp,
    )
    with shared_fits(eigenvectors):  # Analyses observed at the same rows share a design
        quality_rows, fills, skipped = _fit_analyses(
            analysis_indices, read_observed, left_alone,
            lambda ai, read, unowned: _fit_analysis(fit, read, unowned, ai, scored, eaf),
            named, skips == "cells",
        )

    skip_cells, owned = _recorded_skips(skips, skipped, lambda: _owned_frequencies(
        eaf, named, left_alone(_EVERY_ANALYSIS)
    ))
    return BlockCompletionResult(
        block_id=block.block_id, quality_rows=quality_rows, alids=canonical_alids,
        fills=np.concatenate(fills) if fills else np.empty(0, dtype=BLOCK_FILL_DTYPE),
        floored=skips is not None, skips=skip_cells, owned=owned,
    )


def _fit_analyses(
    analysis_indices: Iterable[int], read_observed: Callable[[int], ObservedRead],
    left_alone: Callable[[int], np.ndarray | None],
    fit_one: Callable[[int, ObservedRead, np.ndarray | None], BlockAnalysisResult],
    named: np.ndarray, record_cells: bool,
) -> tuple[list[QualityRow], list[np.ndarray], list[np.ndarray]]:
    """Each Analysis's quality row, owned fills and, where a block records its skipped
    cells (``record_cells``), its skips, in ``analysis_indices``' order."""
    quality_rows: list[QualityRow] = []
    fills: list[np.ndarray] = []
    skipped: list[np.ndarray] = []
    for ai in analysis_indices:
        read = read_observed(ai)
        unowned = left_alone(ai)
        analysis_fills, quality, below = _owned_rows(
            ai, fit_one(ai, read, unowned), named, unowned, np.isnan(read[0])
        )
        fills.append(analysis_fills)
        quality_rows.append(quality)
        if record_cells:  # a Dense block records its owned positions instead
            skipped.append(_skip_records(ai, below))
    return quality_rows, fills, skipped


def _recorded_skips(
    skips: SkipRecord | None, skipped: list[np.ndarray], owned: Callable[[], OwnedFrequencies],
) -> tuple[np.ndarray | None, OwnedFrequencies | None]:
    """A block result's record of its skips, as ``skips`` asks (`run_block`): the skipped
    cells, or the positions every Analysis owns with their panel MAF; neither for 0.3."""
    return (
        _skipped_cells(skipped) if skips == "cells" else None,
        owned() if skips == "positions" else None,
    )


#: How a 0.4.0 block result records its skips below the floor (`run_block`).
SkipRecord = Literal["cells", "positions"]

#: The Analysis index a Dense block's ownership is asked for: it cedes the same positions for
#: every Analysis and has no regions, so any index gives the same mask (`_owned_frequencies`).
_EVERY_ANALYSIS = -1


def _unloaded(block_id: str, skips: SkipRecord | None) -> BlockCompletionResult:
    """A block whose eigendecomposition cannot be loaded: no row, no fill and no skip,
    recorded as its completion records them."""
    return BlockCompletionResult(
        block_id=block_id, quality_rows=[], floored=skips is not None,
        skips=_skipped_cells([]) if skips == "cells" else None,
        owned=OwnedFrequencies.none() if skips == "positions" else None,
    )


def _skip_records(ai: int, below: np.ndarray) -> np.ndarray:
    records = np.empty(len(below), dtype=BLOCK_SKIP_DTYPE)
    records["local_index"] = below
    records["analysis_index"] = ai
    return records


def _skipped_cells(skipped: list[np.ndarray]) -> np.ndarray:
    return np.concatenate(skipped) if skipped else np.empty(0, dtype=BLOCK_SKIP_DTYPE)


def _owned_frequencies(
    eaf: np.ndarray, named: np.ndarray, left_alone: np.ndarray | None
) -> OwnedFrequencies:
    """The positions every Analysis owns in a Dense block (each cedes the same, and none has
    regions), with the panel MAF the floor's gate judged each by (`panel_maf`)."""
    owned = named if left_alone is None else named & ~left_alone
    at = np.flatnonzero(owned).astype(np.int64)
    return OwnedFrequencies(at, panel_maf(eaf[at]).astype(np.float32))


def _fit_analysis(
    fit: Callable[..., BlockAnalysisResult],
    read: ObservedRead,
    unowned: np.ndarray | None,
    ai: int,
    scored: tuple[BlockScoring, ScoreBasis] | None,
    eaf: np.ndarray,
) -> BlockAnalysisResult:
    """Analysis ``ai``'s fit in this block (``fit``, `complete_block_for_analysis` with the
    block's panel bound), or none where a scored completion has nothing to fit (`_fits`)."""
    fill_scoring = None
    if scored is not None:
        scoring, basis = scored
        if not _fits(scoring, ai, read[0], unowned):
            return _nothing_to_fit(read[0], scoring.floors.get(ai), eaf)
        fill_scoring = scoring.of(ai, basis)
    z_dense, se_dense, fill_scoring, n_dense = _analysis_inputs(read, fill_scoring)
    return fit(z_dense, se_dense, scoring=fill_scoring, n_dense=n_dense)


def _fits(
    scoring: BlockScoring, ai: int, z_dense: np.ndarray, unowned: np.ndarray | None
) -> bool:
    """Whether a 0.4.0 completion fits Analysis ``ai`` in this block: always where it
    records a reference N, so a completion with one runs as it always has; otherwise only
    where it may have fills to fit, a missing row it owns and as many observed tags as the
    fit's polynomial gate needs (`impute.min_observed_points`: below it the fit writes no
    fill), and there `BlockScoring.of` refuses it by name (§12.2)."""
    if scoring.known(ai):
        return True
    observed = np.isfinite(z_dense)
    owned = ~observed if unowned is None else ~observed & ~unowned
    return int(observed.sum()) >= min_observed_points() and bool(owned.any())


def _nothing_to_fit(
    z_dense: np.ndarray, floor: float | None, eaf: np.ndarray
) -> BlockAnalysisResult:
    """No fills, for an Analysis without a reference N that has none to fit (`_fits`); its
    targets below its observed MAF floor, where it has one, are skipped all the same, since a
    skip is the target's and not the fit's (#565)."""
    unobserved = np.isnan(z_dense)
    below = (
        np.empty(0, dtype=np.int64) if floor is None
        else np.flatnonzero(unobserved & below_floor(eaf, floor)).astype(np.int64)
    )
    return BlockAnalysisResult(
        None, np.empty(0, dtype=PREPARED_FILL_DTYPE), int(unobserved.sum()) - len(below), below
    )


def read_with_sample_sizes(
    ai: int, block_id: str, observed: tuple[np.ndarray, np.ndarray, np.ndarray],
    reference_n: ReferenceSampleSizes, logger: logging.Logger,
) -> ObservedRead:
    """A reader's read of Analysis ``ai`` in a block whose source keeps its per-variant N:
    its Z, SE and each row's stored N (NaN where none), with a tag whose N is missing
    given the Analysis's reference N (`tag_sample_sizes`), and how many were logged per
    (Analysis, block) while preparing the fit, so a stand-in N is never silent. That
    counts substitutions, not fits: the kernel may still skip the block. An Analysis
    without a reference N keeps its stored N: it is fitted only where it has fills to
    fit, and refused there (§12.2)."""
    z_dense, se_dense, n_dense = observed
    if not reference_n.known(ai):
        return z_dense, se_dense, n_dense
    n_ref = reference_n.of(ai)
    sizes, substituted = tag_sample_sizes(n_dense, z_dense, n_ref)
    if substituted:
        logger.warning(
            "Analysis %d, LD block %s: %d observed tag(s) whose n holds the missing code "
            "given the Analysis's reference N, %g, as their N while preparing the fit (its "
            "largest stored N, or its sample_size where it stores none; epic #556, #587)",
            ai, block_id, substituted, n_ref,
        )
    return z_dense, se_dense, sizes


def tag_sample_sizes(
    n_dense: np.ndarray, z_dense: np.ndarray, reference_n: float
) -> tuple[np.ndarray, int]:
    """Each block row's N for the reference-N fit: the source N at an observed tag, the
    Analysis's ``reference_n`` at one whose stored N is missing, NaN elsewhere; and how
    many tags took the reference N. A source without a per-variant N gives every tag the
    reference N; a tag of one that keeps N but holds none at that row is given it too,
    since the kernel refuses a tag with no N, and its reader logs how many it gave."""
    unknown = np.isfinite(z_dense) & np.isnan(n_dense)
    return np.where(unknown, reference_n, n_dense), int(np.count_nonzero(unknown))


def _analysis_inputs(
    read: ObservedRead, fill_scoring: FillScoring | None
) -> tuple[np.ndarray, np.ndarray, FillScoring | None, np.ndarray | None]:
    """One Analysis's Z and SE, its fills' scoring, and its tags' N: a per-tag N is fitted
    only where fills are scored (the reference-N scale), and only a reader that has one
    gives it (a third array)."""
    n_dense = read[2] if len(read) == 3 and fill_scoring is not None else None
    return read[0], read[1], fill_scoring, n_dense


def _left_alone(
    canonical_alids: list[str | None],
    positions: np.ndarray,
    ceded: CededAlids | None,
    outside: OutsideRegions | None,
) -> Callable[[int], np.ndarray | None]:
    """Per Analysis, the block rows it neither fills nor counts: those no ALID names,
    which are never a Store row (the owner's ruling of 11 Nov 2026, ADR 0039), those
    it cedes, and those outside its regions; None where there are none."""
    named = np.array([alid is not None for alid in canonical_alids], dtype=bool)
    unnamed = None if named.all() else ~named
    ceded_mask = _ceded_masks(canonical_alids, ceded)

    def mask(analysis: int) -> np.ndarray | None:
        masks = [ceded_mask(analysis), unnamed]
        if outside is not None:
            masks.append(outside(analysis, positions))
        present = [m for m in masks if m is not None]
        return np.logical_or.reduce(present) if present else None

    return mask


def _ceded_masks(
    canonical_alids: list[str | None], ceded: CededAlids | None
) -> Callable[[int], np.ndarray | None]:
    """Per Analysis, which block positions it cedes; None where it cedes none.

    Built once per distinct set: a Dense block cedes the same for every Analysis.
    """
    masks: dict[frozenset[str], np.ndarray | None] = {frozenset(): None}

    def mask(analysis: int) -> np.ndarray | None:
        left = frozenset() if ceded is None else ceded(analysis)
        if left not in masks:
            masks[left] = np.array([alid in left for alid in canonical_alids])
        return masks[left]

    return mask


def _owned_rows(
    ai: int,
    result: BlockAnalysisResult,
    named: np.ndarray,
    ceded: np.ndarray | None,
    missing: np.ndarray,
) -> tuple[np.ndarray, QualityRow, np.ndarray]:
    """One Analysis's array fills, quality and owned skips below its observed MAF floor
    (block positions), leaving unowned positions alone.

    Ceded, out-of-region and unnamed positions count as neither filled nor
    missing here (ADR 0072 and the owner's 11 Nov 2026 ruling, ADR 0039), nor as
    below the floor: a target the floor skips counts only where it is owned.
    """
    n_missing = result.n_missing
    prepared = result.fills
    below = result.below_floor
    if ceded is not None:
        keep = ~ceded[prepared["local_index"]]
        skipped = np.zeros(len(ceded), dtype=bool)
        skipped[below] = True
        n_missing += int((~keep).sum()) - int((ceded & missing & ~skipped).sum())
        prepared = prepared[keep]
        below = below[~ceded[below]]
    local = prepared["local_index"]
    unnamed = ~named[local]
    if unnamed.any():
        raise AssertionError(
            f"block position {local[unnamed][0]} names no ALID but was not left alone"
        )
    fills = np.empty(len(prepared), dtype=BLOCK_FILL_DTYPE)
    fills["local_index"] = local
    fills["analysis_index"] = ai
    fills["z"] = prepared["z"]
    fills["se"] = prepared["se"]
    fills["r2_code"] = prepared["r2_code"]
    quality = QualityRow(
        ai, result.pearson_r, len(fills), n_missing, len(below),
        n_observed=int(np.count_nonzero(~missing)),
        r2_pred_scoring=SCORING_METHODS[1] if result.scored else None,
    )
    return fills, quality, below
