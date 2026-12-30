"""`opengwasdb rescale-effects`: put a wrongly scaled Analysis on its true Stored Effect
Scale without rebuilding it (opengwasdb-stores#643, ADR 0122, spec §21.4).

A source's scale is declared, not measured, so a build can store an Analysis on the wrong
one: log odds divided by a "phenotype SD" that a case-control trait does not have, or the
betas of a linear model on 0/1 labelled log odds. Each is one constant factor per Analysis
on beta and SE. Z is the source's own and right, so P, the Top-Hit membership, Clumps and
Rho are right too, and beta is ``z * se`` (spec §6): multiplying the stored SE corrects the
release. An imputed cell takes the same factor, because completion computes its SE as a
constant times the median of the Analysis's observed SEs (`completion.block`, ADR 0116).

- **The factor is never typed.** The table says *why* the scale is wrong (`Basis`), and the
  factor is computed from the release's own `original_sd` and the case and control counts,
  or, for an Analysis declared standardised that no build divided, from the SD its own
  observed cells imply (`store.implied_sd`), which also guards the declared scale; or, for
  an SD a build estimated at a `sample_size` the Analysis's per-variant N contradict, from
  the SD its cells imply at each one's own stored N (`correct_sd`), or, where the release
  keeps none per variant, at the one N the table types (`TYPED_N`), which the factor is
  still measured from; an SD estimated from a panel's frequencies, from the cells that hold
  them, where the panel is of the study's ancestry and the SD is flat across frequency
  bands (`PANEL_FLAT_WITHIN`).
- **Every stored SE.** The release's arrays are walked, and each named `se` is rescaled by
  its layout: the Dense grid, the Overflow in both orders, each Top-Hit tier, and each
  Indexed Variant Subset. A residual plane's codes are not SEs: its Analysis's intercept
  moves by ``log(factor)`` and its exact exceptions are multiplied, so every cell decodes
  times the factor. An SE stored any other way (an `se` this module does not know) refuses
  the release: a copy missed would answer one question on the old scale and another on the
  new.
- **Refused before anything is written**: an Analysis the release does not hold, one already
  rescaled (a second run would apply the factor twice) unless its row names the line it
  follows (`FOLLOWS`), and a basis its metadata contradicts.
- **The recorded N** of an `analysis_level` Analysis may be corrected on any row
  (`SAMPLE_SIZE`), or alone (`sample_size_only`): its imputed cells do not depend on it
  (the reference N cancels from their beta and SE, `completion.block`), so only
  `sample_size` moves, with the `completion_reference_n` a reader states an imputed row's
  `effective_n` from. It is applied before a row's factor is judged, so an SD is measured
  at the N the row ends with.
- **Judged as it is written**: a rescaled SE that overflows the plane, becomes 0, or falls
  below its normal range where the stored one did not, refuses the run. Each shard is
  written whole and read back against what was meant, cells of other Analyses included.
- **Staged and swapped** as `repair-sample-sizes` is (`store.release_edit`,
  `store.swap.ReleaseSwap`): the copy is stamped as a new release, with
  `provenance.effect_rescale` and a `provenance.lineage` entry, and held to what the command
  writes (every other file unchanged). ``into`` writes it to a new path and swaps nothing.

One pass, each shard read once, across the builders' fork pool; only a shard holding a
rescaled Analysis is written.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import re
import shutil
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

from opengwasdb.build.ordered_pool import ordered_map
from opengwasdb.encoding.codec import SE_FLOAT16_MAX
from opengwasdb.encoding.memory import pool_workers
from opengwasdb.layouts.dense.indexed_subsets import (
    restamp_indexed_subsets,
    subset_identity_mismatches,
)
from opengwasdb.model.analyses import (
    COMPLETION_REFERENCE_N,
    spell_reference_n,
    write_analysis_columns,
)
from opengwasdb.model.effect_labels import EFFECT_LABEL_COLUMNS, EFFECT_TYPE, EFFECT_UNIT
from opengwasdb.model.enums import (
    EAF_SOURCE,
    SD_RESCALING_METHODS,
    EafSource,
    EffectType,
    OriginalSdMethod,
    SampleSizeKind,
    SampleSizeScope,
    StoredEffectScale,
    parse_eaf_source,
)
from opengwasdb.store import release_edit
from opengwasdb.store.arrays import open_group_for_write, require_whole_shard_write
from opengwasdb.store.convert import installed_commit, manifest_paths
from opengwasdb.store.effect_relabel import (
    COUNT_COLUMNS,
    labels_after,
    line_labels_agree,
    require_coherent,
    says_counts_unknown,
    sides_labels,
)
from opengwasdb.store.implied_sd import (
    FREQUENCY_BANDS,
    ImpliedSd,
    ImpliedSdRefusal,
    NoGrid,
    grid_n_analyses,
    measure_implied_sds,
)
from opengwasdb.store.implied_sd import (
    METHOD as MEASURED_METHOD,
)
from opengwasdb.store.known_sd import (
    TRAIT_SD,
    TRAIT_SD_EVIDENCE,
    known_sd_columns,
    known_sd_factor,
    known_sd_line_agrees,
    stated_sd,
)
from opengwasdb.store.open import open_store
from opengwasdb.store.rewrite import stamp_manifests
from opengwasdb.store.se_bound import largest_decodable
from opengwasdb.store.swap import (
    ReleaseSwap,
    ReleaseSwapRefusal,
    RunLock,
    held_for_run,
    publish_staged,
    recover_interrupted_publish,
    recover_interrupted_release_swap,
    swap_release,
)
from opengwasdb.store_reader.analyses import read_analyses
from opengwasdb.store_reader.arrays import open_group
from opengwasdb.version import __version__

log = logging.getLogger(__name__)

#: The command, as it names its staged copy and its backup beside a release.
OPERATION = "rescale-effects"
COMMAND = f"opengwasdb {OPERATION}"

#: The provenance key, on the root manifest only.
RECORD = "effect_rescale"


class EffectRescaleRefusal(Exception):
    """A release or a table the command will not act on; the release was not changed."""


class Basis(StrEnum):
    """Why an Analysis's stored scale is wrong, which fixes its factor."""

    #: A log odds or log hazard effect the build divided by `original_sd`, or one whose
    #: trait's SD is not known, back to its `source_units` (ADR 0128): times that SD.
    UNDO_SD = "undo_sd"
    #: The effect of a linear model on a 0/1 outcome, on the outcome's own scale before any
    #: `original_sd` the build divided by: that SD undone, times ``1 / (k (1 - k))`` with
    #: ``k`` the proportion of cases. The usual first-order conversion to log odds.
    LINEAR_0_1 = "linear_0_1"
    #: The numbers are right and only the label is wrong: 1.
    LABEL_ONLY = "label_only"
    #: Declared standardised, and on the trait's own scale, in the unit the table's
    #: `source_unit` states: no build divided it by the SD, which is measured from the
    #: release's observed cells (`store.implied_sd`), and the SE is divided by it: ``1 / s``.
    #: The row then records `s` as a build that estimated it. The result is per SD as the
    #: study's own SEs imply it, of a trait measured in that unit.
    DIVIDE_SD = "divide_sd"
    #: Divided by an SD a build estimated from allele frequency at the Analysis's recorded
    #: `sample_size`, which its per-variant N, kept by the release, contradict: ``s`` is
    #: the SD its observed cells imply at each one's own stored N, the SE is divided by it,
    #: ``1 / s``, and the row records the SD the build would have estimated, its
    #: `original_sd` times ``s``. The table's `stored_n_evidence` says why the stored N, not
    #: the recorded total, is the study's (opengwasdb-stores#647).
    CORRECT_SD = "correct_sd"
    #: Per SD of the trait at its source, and divided again by an SD a build estimated: times
    #: that SD, the release's own `original_sd` (the table's `sd_to_undo` must equal it), and
    #: labelled as a build of a source per SD writes it (`declared_standardised`). The source's
    #: wording (`source_unit`) or an argument from its numbers (`numeric_argument`) says it
    #: was per SD; its undone cells, at the N the row ends with, imply an SD within
    #: `UNDONE_WITHIN` of 1, or the row says why not (`beyond_tolerance`).
    UNDO_ESTIMATE = "undo_estimate"
    #: Per the wrong SD, or per none, of a trait whose SD is known (`store.known_sd`): times
    #: the SD a build divided by, over the table's `trait_sd`, which its `trait_sd_evidence`
    #: states; 1 for a trait its authors standardised. No cell is read, so it is the one for
    #: an interaction, whose cells are no evidence of its trait's SD.
    KNOWN_SD = "known_sd"
    #: Only the recorded sample size is wrong: no cell moves (1), and the scale stands.
    SAMPLE_SIZE_ONLY = "sample_size_only"
    #: Only the effect labels are wrong or missing (ADR 0128): no cell moves (1), and the
    #: scale stands.
    LABELS_ONLY = "labels_only"


_BASES = frozenset(basis.value for basis in Basis)

#: How far a 0/1 outcome's implied SD may be from ``sqrt(k (1 - k))`` for `linear_0_1` to
#: accept a row that no build divided: OGS-00009's 1,846 binary traits are within 9%.
BINARY_WITHIN = 0.15
#: An implied SD this near 1 is standardised already: `divide_sd` has nothing to undo.
STANDARDISED_WITHIN = 0.05
#: The build's own bound on the estimate's dispersion, the MAD of the per-cell implied SDs
#: (opengwasdb-stores' `effect_scale.dispersion_max`, whose `unstable_implied_sd` it marks).
DISPERSION_MAX = 0.5
#: The fewest observed cells an implied SD is accepted from.
MIN_IMPLIED_CELLS = 100
#: An implied SD at each cell's own N this near 1: the SD it was divided by stands, and
#: `correct_sd` has nothing to correct. Set from OGS-00011's 800 `variant_level` Analyses
#: whose SD a build estimated from source frequencies: measured again at their recorded
#: `sample_size`, which gives 1 by construction, 94% are within 5% of 1, so a smaller
#: correction is within the estimate's own reproducibility; the nearest of the 112 published
#: studies to be corrected is 10.05% from 1 above the frequency floor, and one whose N is
#: typed 5.3% (ADR 0122 amendment of 28 December 2026, decision 22).
CORRECTED_WITHIN = 0.05
#: The least minor allele frequency a cell `correct_sd` measures has: a departure from the
#: build's estimator, which takes every frequency. In some studies rarer variants' SEs are
#: far larger than their N explains (Surendran's three, about five times below 5%), and
#: they pull the median up; above 10% the SD is 1.00 at every N (opengwasdb-stores#647,
#: ADR 0122 decision 27). `divide_sd` and `linear_0_1` keep the build's estimator.
CORRECT_SD_MAF_MIN = 0.1
#: How far the SD a `correct_sd` row measures from a panel's frequencies may be, in each of
#: the `FREQUENCY_BANDS`, from the SD over them all. Panel frequencies are not the study's,
#: and where they differ from them the implied SD drifts with frequency; flat, the ratio to
#: the SD estimated at the recorded total no longer depends on them. Of the 106 published
#: OGS-00011 studies corrected from their own frequencies, the median is 0.56% and 25 exceed
#: 2% (at most 4.9%); ieu-a-1006 and ieu-a-29 read from their files are within 0.3% (ADR
#: 0122 decision 28, the orchestrator's ruling of 28 December 2026).
PANEL_FLAT_WITHIN = 0.02
#: How near 1 an `undo_estimate` row's undone cells imply their SD, at the N the row ends
#: with, unless it states why not: 102 of the 129 OGS-00011 studies the owner approved
#: undoing are within it, 66 within 5% (opengwasdb-stores#643; the orchestrator's ruling of
#: 29 December 2026). Conditioning, as in a trio model, raises an SE, and with it the SD it
#: implies, without the effect being on another scale (GCST90275192, 2.14).
UNDONE_WITHIN = 0.15
_LOG_SCALES = (StoredEffectScale.LOG_OR.value, StoredEffectScale.LOG_HAZARD.value)
#: The methods by which a build estimated the SD it divided by: what `undo_estimate` undoes.
#: An SD the source gave (`source_provided`) is the study's own, not an estimate.
_ESTIMATED = frozenset(
    m.value for m in SD_RESCALING_METHODS if m is not OriginalSdMethod.SOURCE_PROVIDED)

#: The `analyses.tsv` columns a rescale may set.
SCALE_COLUMNS = (
    "stored_effect_scale", "original_effect_scale", "original_sd", "original_sd_method",
    "original_sd_dispersion", "sample_size_kind", "n_cases", "n_controls",
)  # fmt: skip
#: The columns a row that corrects the recorded N sets beside them: its `sample_size`, and
#: in a Reference-Completed release the `completion_reference_n` that was the same N.
N_COLUMNS = ("sample_size", COMPLETION_REFERENCE_N)

#: The table's columns; the counts may be blank where the release already holds them, and
#: must equal them where it does.
TABLE_COLUMNS = (
    "analysis_id", "basis", "stored_effect_scale", "n_cases", "n_controls", "source", "reason",
)  # fmt: skip
#: A table's optional columns are named, not placed: any of them, in any order, each once.
#: Each is stated on the rows whose basis reads it, and refused on any other.
#:
#: The unit the source measured the trait in: on a `divide_sd` row, a raw unit ("ordered
#: category code", "count of days per week"). The numbers cannot tell a trait in raw units
#: from one rank-normalised before its model, which `divide_sd` would shrink (standing
#: height, by 1.586); so a reviewer states it, and it is recorded. On an `undo_estimate` row,
#: the source's own words that the trait was standardised, where it has them.
SOURCE_UNIT = "source_unit"
UNIT_TABLE_COLUMNS = (*TABLE_COLUMNS, SOURCE_UNIT)
#: On a `correct_sd` row: why the N the release stores for each variant, not the recorded
#: `sample_size`, is the study's. The numbers cannot always tell: a BOLT-LMM file's `n` can
#: be the effective N, and then the stored N is the wrong one (opengwasdb-stores#647).
STORED_N_EVIDENCE = "stored_n_evidence"
#: On a `correct_sd` row: the one N it measures by where the release keeps no per-variant N
#: for its Analysis (one N on every row of its file, or a column opted out), as the reviewer
#: typed it, a whole number. It is recorded so, on the line's `n`.
TYPED_N = "n"
#: On an `undo_estimate` row: the SD it undoes, which must be the release's `original_sd`.
SD_TO_UNDO = "sd_to_undo"
#: On an `undo_estimate` row whose source has no words for its scale: the argument from its
#: numbers that it was per SD, stating at least one. Recorded as such, not as wording.
NUMERIC_ARGUMENT = "numeric_argument"
#: On an `undo_estimate` row whose undone cells imply an SD beyond `UNDONE_WITHIN` of 1: why.
BEYOND_TOLERANCE = "beyond_tolerance"
#: On any row of an `analysis_level` Analysis: the study's sample size, whole, and the
#: evidence for it, which states it; and, with it, its kind where that changes too.
SAMPLE_SIZE = "sample_size"
SAMPLE_SIZE_EVIDENCE = "sample_size_evidence"
SAMPLE_SIZE_KIND = "sample_size_kind"
#: On a row of an Analysis rescaled already: the `at` of its last line, which it follows.
FOLLOWS = "follows"
OPTIONAL_COLUMNS = (
    SOURCE_UNIT, STORED_N_EVIDENCE, TYPED_N, SD_TO_UNDO, NUMERIC_ARGUMENT, BEYOND_TOLERANCE,
    SAMPLE_SIZE, SAMPLE_SIZE_EVIDENCE, SAMPLE_SIZE_KIND, FOLLOWS, TRAIT_SD,
    TRAIT_SD_EVIDENCE, *EFFECT_LABEL_COLUMNS,
)  # fmt: skip
_WHOLE = re.compile(r"[1-9][0-9]*")
#: A whole number as evidence states one: with or without thousands separators, never a
#: decimal's digits ("19,705" and "19705", not the 1 or 06 of "1.06").
_STATED_NUMBER = re.compile(r"(?<![\w.,])(\d{1,3}(?:,\d{3})+|\d+)(?![\w,]?\d|\.\d)")
#: An `analysis_label` that names an interaction or joint test (OGS-00011's "HDL x anxiety
#: interaction (2df test)"): its SE depends on how common the exposure is as well, so the
#: SD its cells imply is no evidence of the trait's, and `correct_sd` refuses it. A joint
#: in the body ("Joint pain") is not one.
_SAYS_INTERACTION = re.compile(
    r"interaction|\bjoint\s+(?:test|analysis|model)|\b\d\s*df\b|\bg\s*x\s*e\b", re.IGNORECASE)
#: A `stored_n_evidence` that says the stored N is an effective one: refused.
#: Evidence that names the frequencies an SD was estimated over as its fault.
_SAYS_FREQUENCY = re.compile(r"frequenc|\brare\b|\bmaf\b", re.IGNORECASE)
_SAYS_EFFECTIVE = re.compile(r"effective|\bn[\s_-]*eff\b|\bneff|\bbolt", re.IGNORECASE)
#: A `source_unit` that says the trait was standardised already: refused.
#: A word that negates the one after it ("unstandardised", "non-standardized", "not normalised")
#: makes it say the opposite.
_NOT = r"(?<!un)(?<!non)(?<!non-)(?<!non )(?<!not )"
_SAYS_STANDARDISED = re.compile(
    rf"\bs\.?d\.?s?\b|standard[\s_-]*deviation|{_NOT}standardi[sz]|z[\s_-]*score|\brank"
    rf"|{_NOT}normali[sz]|inverse[\s_-]*normal",
    re.IGNORECASE,
)

RECORD_KEYS = frozenset({"command", "analyses"})
LINE_KEYS = frozenset({
    "analysis_id", "basis", "factor", "from", "to", "source", "reason", "opengwasdb_version", "at",
})
#: On a line whose factor or guard read the Analysis's cells: the SD they implied, its
#: dispersion and how many cells it is a median of (`store.implied_sd`); on a `correct_sd`
#: line also the stored N it used (`n`: least, median, most).
IMPLIED_KEY = "implied_sd"
IMPLIED_KEYS = frozenset({"sd", "dispersion", "cells"})
STORED_N_KEYS = frozenset({"min", "median", "max"})
#: On a `correct_sd` line: the same cells measured at the recorded `sample_size`.
IMPLIED_AT_KEY = "implied_sd_at_sample_size"
#: On a `correct_sd` line: every usable cell of the same windows at its own N, whatever its
#: frequency, beside `implied_sd`'s above the floor (its `maf_min`).
IMPLIED_ALL_KEY = "implied_sd_all_frequencies"
#: On a `correct_sd` line whose frequencies are a panel's: the release's panel, its id and
#: ancestry (`provenance.completion`), which the study's assigned ancestry and its evidence
#: name; and `implied_sd`'s cells in each of the `FREQUENCY_BANDS` (`bands`) with the limit
#: each was held to (`within`, `PANEL_FLAT_WITHIN`).
PANEL_KEY = "frequency_panel"
PANEL_KEYS = frozenset({"ld_panel_id", "ancestry"})
BANDS_KEY = "implied_sd_by_frequency"
BAND_KEYS = frozenset({"maf_min", "maf_max", "sd", "dispersion", "cells", "n"})
#: How much a model's bound on an SE (`store.se_bound`) is widened for its rounding: the moved
#: intercept's `INTERCEPT_RTOL` and the `float32` an SE decodes to.
BOUND_SLACK = 2e-6

_LINE_TEXT = ("analysis_id", "source", "reason", "opengwasdb_version", "at")


# ── The table, judged against the release ─────────────────────────────────────


@dataclass(frozen=True)
class Rescale:
    """One Analysis's correction: its factor and its scale columns before and after."""

    analysis_id: str
    analysis_index: int
    basis: Basis
    factor: float
    before: Mapping[str, str]
    after: Mapping[str, str]
    source: str
    reason: str
    #: What its cells implied, where its basis read them.
    implied: ImpliedSd | None = None
    #: The unit its source measured the trait in, for `divide_sd` only.
    source_unit: str = ""
    #: Why its stored N are the study's, for `correct_sd` only.
    stored_n_evidence: str = ""
    #: The N typed for it, for a `correct_sd` row whose Analysis keeps no per-variant N.
    typed_n: str = ""
    #: The release's panel whose frequencies its cells hold, for a `correct_sd` row of one.
    panel: Mapping[str, str] | None = None
    #: For an `undo_estimate` row: its argument from the source's numbers, where it has no
    #: wording, and why its undone cells imply an SD beyond `UNDONE_WITHIN`, where they do.
    numeric_argument: str = ""
    beyond_tolerance: str = ""
    #: The evidence for the sample size it records, where its row corrects that.
    sample_size_evidence: str = ""
    #: The `at` of the line it follows, for a second rescale of its Analysis.
    follows: str = ""
    #: The trait's SD and its evidence, for `known_sd` only.
    trait_sd: str = ""
    trait_sd_evidence: str = ""

    def stated(self) -> dict[str, str]:
        """What its row stated that its line carries where stated, by line key."""
        return {SOURCE_UNIT: self.source_unit, NUMERIC_ARGUMENT: self.numeric_argument,
                BEYOND_TOLERANCE: self.beyond_tolerance,
                SAMPLE_SIZE_EVIDENCE: self.sample_size_evidence, FOLLOWS: self.follows,
                TRAIT_SD: self.trait_sd, TRAIT_SD_EVIDENCE: self.trait_sd_evidence}

    def record(self, at: str) -> dict[str, Any]:
        """Its line of `provenance.effect_rescale.analyses`."""
        line = {
            "analysis_id": self.analysis_id,
            "basis": self.basis.value,
            "factor": self.factor,
            "from": dict(self.before),
            "to": dict(self.after),
            "source": self.source,
            "reason": self.reason,
            "opengwasdb_version": __version__,
            "at": at,
        }
        if self.implied is not None:
            line[IMPLIED_KEY] = self.implied.as_dict()
        line.update({key: value for key, value in self.stated().items() if value})
        if self.basis is Basis.CORRECT_SD:
            assert self.implied is not None and self.implied.at_sample_size is not None
            assert self.implied.all_frequencies is not None
            line[IMPLIED_AT_KEY] = self.implied.at_sample_size.as_dict()
            line[IMPLIED_ALL_KEY] = self.implied.all_frequencies.as_dict()
            line[STORED_N_EVIDENCE] = self.stored_n_evidence
            if self.typed_n:
                line[TYPED_N] = self.typed_n
            if self.panel is not None:
                line[PANEL_KEY] = dict(self.panel)
                line[BANDS_KEY] = _bands_record(self.implied)
        return line


def _bands_record(implied: ImpliedSd) -> dict[str, Any]:
    """`implied_sd`'s cells in each frequency band, and the limit each was held to."""
    return {"bands": [{"maf_min": low, "maf_max": high, **band.as_dict()}
                      for (low, high), band in zip(FREQUENCY_BANDS, implied.by_band, strict=True)],
            "within": PANEL_FLAT_WITHIN}


def read_table(path: Path) -> list[dict[str, str]]:
    """The reviewed table's rows, its columns and ids checked: every one of
    `TABLE_COLUMNS`, and any of `OPTIONAL_COLUMNS`, in any order, each once."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        wrong = _wrong_columns(list(reader.fieldnames or ()))
        if wrong:
            raise EffectRescaleRefusal(
                f"{path}: its columns are not {', '.join(TABLE_COLUMNS)} and any of "
                f"{', '.join(OPTIONAL_COLUMNS)}, each once: {', '.join(wrong)}"
            )
        rows = [{**dict.fromkeys(OPTIONAL_COLUMNS, ""), **_stripped(row)} for row in reader]
    _require_one_row_each(path, rows)
    return rows


def _wrong_columns(names: Sequence[str]) -> list[str]:
    """A header's faults: each required column it lacks, each it names that is not one, and each
    it names twice."""
    known = (*TABLE_COLUMNS, *OPTIONAL_COLUMNS)
    return [*(f"no {name}" for name in TABLE_COLUMNS if name not in names),
            *(name for name in names if name not in known),
            *(name for name, times in Counter(names).items() if times > 1)]


def _require_one_row_each(path: Path, rows: Sequence[Mapping[str, str]]) -> None:
    if not rows:
        raise EffectRescaleRefusal(f"{path} names no Analysis")
    named = Counter(row["analysis_id"] for row in rows)
    twice = sorted(aid for aid, times in named.items() if times > 1)
    if twice:
        raise EffectRescaleRefusal(f"{path} names {', '.join(twice)} more than once")


def _stripped(row: Mapping[str, str | None]) -> dict[str, str]:
    return {key: (value or "").strip() for key, value in row.items()}


def plan_rescales(
    rows: Sequence[Mapping[str, str]], held: Sequence[Mapping[str, str]],
    history: Mapping[str, Sequence[Mapping[str, Any]]],
    measured: Mapping[str, ImpliedSd] | None = None,
    unmeasured: Mapping[str, str] | None = None,
    panel: Mapping[str, str] | None = None,
) -> tuple[list[Rescale], list[str]]:
    """Each table row judged against the release's `analyses.tsv` rows (``held``), the
    lines it records of each Analysis rescaled already (``history``, in order) and, for
    those `to_measure` names, what their cells imply (``measured``) or why they were not
    measured (``unmeasured``), and the panel the release was completed on (``panel``),
    whose frequencies an Analysis that reported none holds: the plans, and every fault,
    each naming its Analysis."""
    measured, unmeasured = measured or {}, unmeasured or {}
    by_id = {row["analysis_id"]: (index, row) for index, row in enumerate(held)}
    plans, faults = [], []
    for row in rows:
        aid = row["analysis_id"]
        fault = _unplannable(aid, row, by_id, history, unmeasured)
        if fault is None:
            try:
                plans.append(_judged(row, *by_id[aid], measured.get(aid), panel))
            except ValueError as exc:
                fault = f"{aid!r}: {exc}"
        faults.extend([] if fault is None else [fault])
    return sorted(plans, key=lambda plan: plan.analysis_index), faults


def _unplannable(
    aid: str, row: Mapping[str, str], by_id: Mapping[str, Any],
    history: Mapping[str, Sequence[Mapping[str, Any]]], unmeasured: Mapping[str, str],
) -> str | None:
    """Why a row is refused before its basis is judged, or None."""
    if aid not in by_id:
        return f"{aid!r} is not in the release"
    fault = _history_fault(aid, row, by_id[aid][1], history.get(aid, ()))
    if fault is not None:
        return fault
    if aid in unmeasured:
        return f"{aid!r}: {row['basis']}: {unmeasured[aid]}"
    return None


def _history(lines: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    """The release's lines by Analysis, each Analysis's in the order they were written."""
    found: dict[str, list[Mapping[str, Any]]] = {}
    for line in lines:
        found.setdefault(line["analysis_id"], []).append(line)
    return found


def _history_fault(
    aid: str, row: Mapping[str, str], held: Mapping[str, str],
    lines: Sequence[Mapping[str, Any]],
) -> str | None:
    """Why a row cannot follow what the release records of its Analysis, or None.

    A factor is applied once: an Analysis whose cells a line rescaled is refused, unless the
    row names the line it follows (`FOLLOWS`), still its last, so the same table run twice is
    refused as before. A row that moves no cell (`sample_size_only`) is never a second
    rescale. Either way the release's row must be what its last line wrote: the factor
    follows from it, and one edited since would be undone by an SD nothing records."""
    return _follow_fault(aid, row, lines) or _drift_fault(aid, held, lines)


def _follow_fault(
    aid: str, row: Mapping[str, str], lines: Sequence[Mapping[str, Any]]
) -> str | None:
    """Why a row's `FOLLOWS` does not make it the next line of its Analysis, or None."""
    follows, rescaled = row.get(FOLLOWS, ""), _rescaled(lines)
    if row["basis"] in _MOVES_NO_CELL:
        return None if not follows else (
            f"{aid!r}: {row['basis']} moves no cell, so it follows no line: its factor is 1, "
            f"and the record carries {FOLLOWS} only on a second factor"
        )
    if not follows:
        return None if not rescaled else (
            f"{aid!r} was rescaled already ({RECORD}); its factor is applied once, unless the "
            f"table's {FOLLOWS} names its last line"
        )
    if not rescaled:
        return f"{aid!r}: follows {follows!r}, but no line records its cells rescaled"
    if follows != lines[-1]["at"]:
        return (
            f"{aid!r}: follows {follows!r}, not the at of its last line ({lines[-1]['at']!r}): "
            "its factor is applied once"
        )
    return None


#: The bases whose factor is 1 by definition: a row of one is never a second rescale.
_MOVES_NO_CELL = frozenset(
    {Basis.LABEL_ONLY.value, Basis.SAMPLE_SIZE_ONLY.value, Basis.LABELS_ONLY.value})
#: The bases whose row's scale and counts stand.
_KEEPS_SCALE = frozenset({Basis.SAMPLE_SIZE_ONLY, Basis.LABELS_ONLY})


def _rescaled(lines: Iterable[Mapping[str, Any]]) -> bool:
    """Whether a line of an Analysis multiplied its cells."""
    return any(line["factor"] != 1.0 for line in lines)


def _plain(text: str) -> bool:
    """Whether text holds no control character: one line of a table cell."""
    return all(ord(char) >= 32 for char in text)


def _drift_fault(
    aid: str, held: Mapping[str, str], lines: Sequence[Mapping[str, Any]]
) -> str | None:
    """Where the release's row is not what its Analysis's lines wrote, each column as the last
    line that wrote it left it (an N an earlier line recorded included), or None."""
    wrote: dict[str, str] = {}
    for line in lines:  # each column as the last line that wrote it left it
        wrote.update(line["to"])
    drifted = [column for column in (*SCALE_COLUMNS, *N_COLUMNS, *EFFECT_LABEL_COLUMNS)
               if column in wrote and held.get(column, "") != wrote[column]]
    if not drifted:
        return None
    return f"{aid!r}: " + "; ".join(
        f"its {column} {held.get(column, '')!r} is not what the line it follows wrote "
        f"({wrote[column]!r})" for column in drifted)


def to_measure(
    rows: Sequence[Mapping[str, str]], held: Sequence[Mapping[str, str]]
) -> list[str]:
    """The Analyses whose basis reads their cells: every `divide_sd`, `correct_sd` and
    `undo_estimate`, and a `linear_0_1` of an Analysis declared standardised that no build
    divided."""
    by_id = {row["analysis_id"]: row for row in held}
    return [row["analysis_id"] for row in rows if row["analysis_id"] in by_id and (
        row["basis"] in (Basis.DIVIDE_SD.value, Basis.CORRECT_SD.value,
                         Basis.UNDO_ESTIMATE.value)
        or (row["basis"] == Basis.LINEAR_0_1.value and _undivided(by_id[row["analysis_id"]])))]


def _undivided(held: Mapping[str, str]) -> bool:
    """Whether an Analysis is labelled SD Units because its source said so, and no build
    divided it by anything (spec §7)."""
    return (held.get("stored_effect_scale", "") == StoredEffectScale.SD.value
            and held.get("original_sd_method", "") == OriginalSdMethod.DECLARED_STANDARDISED.value)


def _judged(
    row: Mapping[str, str], index: int, held: Mapping[str, str], implied: ImpliedSd | None,
    panel: Mapping[str, str] | None = None,
) -> Rescale:
    _require_vocabulary(row)
    basis, target = Basis(row["basis"]), row["stored_effect_scale"]
    _require_undo_estimate_columns(row, basis)
    unit = _source_unit(row, basis)
    evidence = _stored_n_evidence(row, basis)
    resized = _resized(row, basis, held)
    labels = _relabelled(row, basis, held)
    counts = _counts(row, basis, held, target)
    sd, sd_evidence = stated_sd(row, wanted=basis is Basis.KNOWN_SD)
    factor = (known_sd_factor(target, held, _divided_by(held), sd) if sd
              else _FACTOR[basis](target, held, counts, implied))
    _require_undo(basis, row, held, implied, factor)
    panel = _flat_panel(basis, held, implied, panel)
    before = {key: held.get(key, "") for key in (*SCALE_COLUMNS, *resized, *labels)}
    ended = {**held, **counts, **labels}
    after = {**before, **counts, **labels,
             **(known_sd_columns(sd) if sd
                else _after(basis, target, factor, ended, implied, unit)),
             **resized}
    require_coherent(held, after, uncounted=target in _LOG_SCALES and not any(counts.values()))
    if after == before and factor == 1.0:
        raise ValueError("nothing to correct: neither its values nor its label would change")
    return Rescale(row["analysis_id"], index, basis, factor, before, after,
                   row["source"], row["reason"], implied, unit, evidence, row.get(TYPED_N, ""),
                   panel, row.get(NUMERIC_ARGUMENT, ""), row.get(BEYOND_TOLERANCE, ""),
                   row.get(SAMPLE_SIZE_EVIDENCE, ""), row.get(FOLLOWS, ""), sd, sd_evidence)


def _relabelled(
    row: Mapping[str, str], basis: Basis, held: Mapping[str, str]
) -> dict[str, str]:
    """The effect labels a row leaves its Analysis with (`labels_after`); refused where a
    `labels_only` row states none and where a `sample_size_only` row states one, and where a
    row would take an Analysis out of `source_units`."""
    leaving = held.get("stored_effect_scale", "") == StoredEffectScale.SOURCE_UNITS.value
    if leaving and basis not in _KEEPS_SCALE:
        raise ValueError("no basis takes an Analysis out of source_units, whose SD is not known")
    labels = labels_after(row, held)
    if basis is Basis.LABELS_ONLY and not labels:
        raise ValueError(f"labels_only needs one of {', '.join(EFFECT_LABEL_COLUMNS)} to set")
    if basis is Basis.SAMPLE_SIZE_ONLY and labels:
        raise ValueError("sample_size_only sets no effect label: labels_only does, and may "
                         f"record a {SAMPLE_SIZE} too")
    return labels


def _counts(
    row: Mapping[str, str], basis: Basis, held: Mapping[str, str], target: str
) -> dict[str, str]:
    """The case and control counts a row leaves its Analysis with. A log scale needs both,
    unless the row says they are not known (`says_counts_unknown`) or keeps the scale."""
    _require_counts_agree(row, held)
    if says_counts_unknown(row, target, allowed=basis in (Basis.UNDO_SD, Basis.LABEL_ONLY)):
        return dict.fromkeys(COUNT_COLUMNS, "")
    counts = {key: row[key] or held.get(key, "") for key in COUNT_COLUMNS}
    if target in _LOG_SCALES and basis not in _KEEPS_SCALE:
        _require_counts(counts, target)
    return counts


def _require_undo(
    basis: Basis, row: Mapping[str, str], held: Mapping[str, str], implied: ImpliedSd | None,
    factor: float,
) -> None:
    """An `undo_estimate` row's SD to undo, and its undone cells, judged (`_require_sd_to_undo`,
    `_require_undone`); nothing for any other basis."""
    if basis is Basis.UNDO_ESTIMATE:
        _require_sd_to_undo(row, held)
        _require_undone(row, implied, factor)


def _require_undo_estimate_columns(row: Mapping[str, str], basis: Basis) -> None:
    """The columns only an `undo_estimate` row states, refused on any other."""
    if basis is Basis.UNDO_ESTIMATE:
        return
    for column in (SD_TO_UNDO, NUMERIC_ARGUMENT, BEYOND_TOLERANCE):
        if row.get(column, ""):
            raise ValueError(f"{column} is stated for undo_estimate only, not {basis.value}")


def _resized(row: Mapping[str, str], basis: Basis, held: Mapping[str, str]) -> dict[str, str]:
    """The N columns a row sets: its `sample_size`, the `completion_reference_n` that was the
    same N where the release was completed, and its `sample_size_kind` where it states one;
    none where it states no sample size. Refused for an Analysis whose N its cells keep, for
    an N that is no whole number or that its evidence does not state, and for a `correct_sd`
    row whose typed N is another: its SD is measured at the N it records."""
    new, kind = row.get(SAMPLE_SIZE, ""), row.get(SAMPLE_SIZE_KIND, "")
    if not new:
        _require_no_n(row, basis)
        return {}
    _require_n_not_kept(held)
    _require_stated_n(new, row.get(SAMPLE_SIZE_EVIDENCE, ""))
    _require_kind(kind)
    _require_typed_n_agrees(row, basis, new)
    columns = {SAMPLE_SIZE: new, "sample_size_kind": kind}
    if held.get(COMPLETION_REFERENCE_N, ""):
        columns[COMPLETION_REFERENCE_N] = spell_reference_n(float(new))
    return {key: value for key, value in columns.items() if value}


def _require_no_n(row: Mapping[str, str], basis: Basis) -> None:
    """A row that records no sample size states neither its evidence nor its kind, and is no
    `sample_size_only` row, which records nothing else."""
    for column in (SAMPLE_SIZE_EVIDENCE, SAMPLE_SIZE_KIND):
        if row.get(column, ""):
            raise ValueError(f"{column} is stated with a {SAMPLE_SIZE} only")
    if basis is Basis.SAMPLE_SIZE_ONLY:
        raise ValueError(f"sample_size_only needs the {SAMPLE_SIZE} to record")


def _require_n_not_kept(held: Mapping[str, str]) -> None:
    """An Analysis whose N its cells keep (`variant_level`) has no one N to record."""
    scope = held.get("sample_size_scope", "")
    if scope == SampleSizeScope.VARIANT_LEVEL.value:
        raise ValueError(
            f"its N is kept per variant (sample_size_scope {scope!r}): its cells hold it, and "
            "the recorded total is not the N anything was measured or completed at"
        )


def _require_stated_n(new: str, evidence: str) -> None:
    """A recorded N is a whole number of people that its evidence states as a number."""
    if not _WHOLE.fullmatch(new):
        raise ValueError(f"its {SAMPLE_SIZE} {new!r} is no whole number of people")
    if not (evidence and _plain(evidence)):
        raise ValueError(f"a {SAMPLE_SIZE} needs the {SAMPLE_SIZE_EVIDENCE}")
    stated = sorted({int(found.replace(",", "")) for found in _STATED_NUMBER.findall(evidence)})
    if int(new) not in stated:
        raise ValueError(
            f"its {SAMPLE_SIZE} {int(new):,} is not a number its {SAMPLE_SIZE_EVIDENCE} "
            f"states ({', '.join(f'{n:,}' for n in stated) or 'none'})"
        )


def _require_kind(kind: str) -> None:
    """A `sample_size_kind` a row states is one of the vocabulary's."""
    kinds = sorted(member.value for member in SampleSizeKind)
    if kind and kind not in kinds:
        raise ValueError(f"its {SAMPLE_SIZE_KIND} {kind!r} is not one of {kinds}")


def _require_typed_n_agrees(row: Mapping[str, str], basis: Basis, new: str) -> None:
    """A `correct_sd` row's typed N is the N it records: its SD is measured at it."""
    typed = row.get(TYPED_N, "")
    if basis is Basis.CORRECT_SD and typed and typed != new:
        raise ValueError(
            f"correct_sd: its {TYPED_N} {typed} and its {SAMPLE_SIZE} {new} disagree: its SD "
            "is measured at the N it records"
        )


def _require_sd_to_undo(row: Mapping[str, str], held: Mapping[str, str]) -> None:
    """An `undo_estimate` row's `sd_to_undo` is the SD the release records dividing by: the
    table states it, so a list kept from before a correction is refused rather than undone
    by an SD the cells no longer carry (GCST90239655's 1.24335, which the correction of the
    114 moved to 1.10438)."""
    given = row.get(SD_TO_UNDO, "")
    if not given:
        raise ValueError(
            f"undo_estimate needs the {SD_TO_UNDO}: the SD it undoes, as the release records it")
    if _count(given) != _count(held.get("original_sd", "")):
        raise ValueError(
            f"undo_estimate: its {SD_TO_UNDO} {given} is not the release's original_sd "
            f"{held.get('original_sd', '')}: the SD undone is the one its cells were divided by"
        )


def _require_undone(row: Mapping[str, str], implied: ImpliedSd | None, factor: float) -> None:
    """An `undo_estimate` row's undone cells imply an SD within `UNDONE_WITHIN` of 1, at the
    N the row ends with, or the row says why not (`beyond_tolerance`); a reason where none is
    needed is refused too, so that the line records only what the cells call for."""
    sd = _measured(implied, "undo_estimate") * factor
    assert implied is not None
    at = "at its recorded sample_size" if implied.n is None else (
        f"at N {implied.n.min:,}" if implied.n.min == implied.n.max
        else f"at N {implied.n.min:,} to {implied.n.max:,}")
    off, beyond = abs(sd - 1.0), row.get(BEYOND_TOLERANCE, "")
    if not off <= UNDONE_WITHIN and not beyond:
        raise ValueError(
            f"undo_estimate: undone, its cells imply an SD of {sd:.4g} {at}, {off:.0%} from 1 "
            f"(more than {UNDONE_WITHIN:.0%}): {BEYOND_TOLERANCE} must say why"
        )
    if off <= UNDONE_WITHIN and beyond:
        raise ValueError(
            f"undo_estimate: undone, its cells imply an SD of {sd:.4g} {at}, within "
            f"{UNDONE_WITHIN:.0%} of 1: {BEYOND_TOLERANCE} has nothing to explain"
        )


def _flat_panel(
    basis: Basis, held: Mapping[str, str], implied: ImpliedSd | None,
    panel: Mapping[str, str] | None,
) -> Mapping[str, str] | None:
    """The panel whose frequencies a `correct_sd` Analysis's cells hold, once the SD they
    imply is found flat (`_require_flat`); None for any other row."""
    if basis is not Basis.CORRECT_SD or not _is_panels(held):
        return None
    _require_flat(implied, panel)
    return panel


def _is_panels(held: Mapping[str, str]) -> bool:
    """Whether an Analysis's `eaf` cells are a reference panel's (`eaf_source`)."""
    return parse_eaf_source(held.get(EAF_SOURCE), held["analysis_id"]) is EafSource.REFERENCE_PANEL


def _require_flat(implied: ImpliedSd | None, panel: Mapping[str, str] | None) -> None:
    """A `correct_sd` SD measured from a panel's frequencies is flat across the frequency
    bands, each band within `PANEL_FLAT_WITHIN` of the SD over them all and measured from
    enough cells; refused otherwise, naming each band."""
    assert implied is not None and panel is not None
    faults = []
    for (low, high), band in zip(FREQUENCY_BANDS, implied.by_band, strict=True):
        if not band.cells >= MIN_IMPLIED_CELLS:
            faults.append(f"{band.cells} cells between {low:.0%} and {high:.0%}")
        elif not abs(band.sd / implied.sd - 1.0) <= PANEL_FLAT_WITHIN:
            faults.append(f"{band.sd:.4g} between {low:.0%} and {high:.0%}")
    if len(implied.by_band) != len(FREQUENCY_BANDS) or faults:
        raise ValueError(
            f"correct_sd: its frequencies are {panel['ld_panel_id']}'s, and the SD they imply "
            f"({implied.sd:.4g}) is not flat across frequency bands within "
            f"{PANEL_FLAT_WITHIN:.0%}, each from at least {MIN_IMPLIED_CELLS} cells: "
            f"{'; '.join(faults) or 'no bands measured'}"
        )


def _source_unit(row: Mapping[str, str], basis: Basis) -> str:
    """The unit a `divide_sd` row states its source measured the trait in; refused where it
    is missing or says the trait was standardised, and on any basis but `undo_estimate`,
    whose source's wording says the opposite (`_standardised_wording`)."""
    unit = row.get(SOURCE_UNIT, "")
    if basis is Basis.UNDO_ESTIMATE:
        return _standardised_wording(row, unit)
    if basis is not Basis.DIVIDE_SD:
        if unit:
            raise ValueError(
                f"{SOURCE_UNIT} is stated for divide_sd or undo_estimate only, not {basis.value}")
        return ""
    if not unit:
        raise ValueError(
            f"divide_sd needs the {SOURCE_UNIT} its source measured the trait in: its numbers "
            "cannot tell raw units from a trait rank-normalised before its model"
        )
    if _SAYS_STANDARDISED.search(unit) or any(ord(char) < 32 for char in unit):
        raise ValueError(
            f"divide_sd: {SOURCE_UNIT} {unit!r} is not a raw unit: a trait standardised "
            "before its model has no SD left to divide by"
        )
    return unit


def _standardised_wording(row: Mapping[str, str], unit: str) -> str:
    """What says an `undo_estimate` row's source was per SD: its own words (`source_unit`),
    which must say so, or, where it has none, an argument from its numbers
    (`numeric_argument`), which must state one (thirty of OGS-00011's rest on numbers alone:
    the orchestrator's ruling of 29 December 2026). One or the other, recorded as given."""
    argument = row.get(NUMERIC_ARGUMENT, "")
    _require_one_way_in(unit, argument)
    if unit and not _SAYS_STANDARDISED.search(unit):
        raise ValueError(
            f"undo_estimate: {SOURCE_UNIT} {unit!r} does not say the trait was standardised: "
            "a trait in raw units is divided by its SD rightly")
    if argument and not re.search(r"\d", argument):
        raise ValueError(
            f"undo_estimate: its {NUMERIC_ARGUMENT} {argument!r} states no number: an argument "
            "from the source's numbers names them")
    return unit


def _require_one_way_in(unit: str, argument: str) -> None:
    """An `undo_estimate` row states the source's words or an argument from its numbers: one
    of them, in plain text."""
    if unit and argument:
        raise ValueError(
            f"undo_estimate states one of {SOURCE_UNIT} and {NUMERIC_ARGUMENT}, not both: the "
            "source's words, or an argument from its numbers where it has none")
    if not (unit or argument):
        raise ValueError(
            f"undo_estimate needs the source's wording ({SOURCE_UNIT}) or a {NUMERIC_ARGUMENT} "
            "that its effects were per SD: a build's estimate is undone on evidence only")
    if not _plain(unit + argument):
        raise ValueError("undo_estimate: its evidence holds a control character")


def _after(
    basis: Basis, target: str, factor: float, held: Mapping[str, str],
    implied: ImpliedSd | None, unit: str,
) -> dict[str, str]:
    """The scale columns a basis sets: a `correct_sd` row's SD and dispersion alone, and a
    `sample_size_only` or `labels_only` row's none; any other's what a build on ``target`` writes, a
    `divide_sd` row's estimate and unit too."""
    if basis is Basis.CORRECT_SD:
        return _corrected_columns(factor, held, implied)
    if basis in _KEEPS_SCALE:
        return {}
    columns = _scale_columns(target, held)
    if basis is Basis.DIVIDE_SD:
        columns.update(_estimated_columns(factor, implied), original_effect_scale=unit)
    return columns


def _stored_n_evidence(row: Mapping[str, str], basis: Basis) -> str:
    """Why a `correct_sd` row's stored N are the study's, as the table states it; refused
    where it is missing or says the stored N is an effective one, and on any other basis,
    as an N typed for it is (`TYPED_N`, judged with its release by `_no_n_to_measure_by`)."""
    evidence = row.get(STORED_N_EVIDENCE, "")
    if basis is not Basis.CORRECT_SD:
        if evidence:
            raise ValueError(
                f"{STORED_N_EVIDENCE} is stated for correct_sd only, not {basis.value}")
        if row.get(TYPED_N, ""):
            raise ValueError(f"{TYPED_N} is typed for correct_sd only, not {basis.value}")
        return ""
    if not evidence:
        raise ValueError(
            f"correct_sd needs the {STORED_N_EVIDENCE} that the N the release stores for each "
            "variant, not the recorded sample_size, is the study's: a BOLT-LMM file's n can "
            "be the effective N, and its numbers cannot always tell"
        )
    if _SAYS_EFFECTIVE.search(evidence) or any(ord(char) < 32 for char in evidence):
        raise ValueError(
            f"correct_sd: {STORED_N_EVIDENCE} {evidence!r} says the stored N may be an "
            "effective one: then the recorded sample_size, not the stored N, is the study's"
        )
    return evidence


def _require_counts_agree(row: Mapping[str, str], held: Mapping[str, str]) -> None:
    """A count the table gives equals the one the release holds, where it holds one: the
    factor of a log scale rests on them, and a table that restates them otherwise would
    change it (OGS-00009's heart attack, 8,554 cases where the release holds 10,693: 24%)."""
    for key in COUNT_COLUMNS:
        given, stored = row[key], held.get(key, "").strip()
        if given and stored and _count(given) != _count(stored):
            raise ValueError(
                f"{key} {given} contradicts the release's {stored}: leave it blank to keep "
                "the release's"
            )


def _count(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return math.nan


def _require_vocabulary(row: Mapping[str, str]) -> None:
    if row["basis"] not in _BASES:
        raise ValueError(f"basis {row['basis']!r} is none of {sorted(_BASES)}")
    if row["stored_effect_scale"] not in {scale.value for scale in StoredEffectScale}:
        raise ValueError(f"stored_effect_scale {row['stored_effect_scale']!r} is not a scale")
    if not (row["source"] and row["reason"]):
        raise ValueError("a correction states its source and its reason")


def _require_counts(counts: Mapping[str, str], target: str) -> None:
    for key, value in counts.items():
        if not value.isdigit() or int(value) < 1:
            raise ValueError(f"{target} needs a positive whole {key}, not {value!r}")


def _undo_sd(
    target: str, held: Mapping[str, str], _counts: Mapping[str, str], _implied: ImpliedSd | None
) -> float:
    if target not in (*_LOG_SCALES, StoredEffectScale.SOURCE_UNITS.value):
        raise ValueError(f"undo_sd gives log odds, a log hazard or source units, not {target!r}")
    divided_by = _divided_by(held)
    if divided_by is None:
        raise ValueError(
            f"undo_sd: its original_sd_method {held.get('original_sd_method', '')!r} "
            "divided nothing"
        )
    return divided_by


def _linear_0_1(
    target: str, held: Mapping[str, str], counts: Mapping[str, str], implied: ImpliedSd | None
) -> float:
    """A row labelled SD Units that no build divided is accepted only where its cells say
    it is on the 0/1 scale: an implied SD within `BINARY_WITHIN` of ``sqrt(k (1 - k))``.
    A source that standardised a 0/1 outcome would imply 1, and its factor would differ."""
    if target != StoredEffectScale.LOG_OR.value:
        raise ValueError(f"linear_0_1 gives log odds only, not {target!r}")
    scale, divided_by = held.get("stored_effect_scale", ""), _divided_by(held)
    cases, controls = int(counts["n_cases"]), int(counts["n_controls"])
    k = cases / (cases + controls)
    if divided_by is None and scale != StoredEffectScale.LOG_OR.value:
        if not _undivided(held):
            raise ValueError(
                f"linear_0_1: a {scale!r} Analysis no SD divided is not on its outcome's 0/1 "
                "scale"
            )
        expected = math.sqrt(k * (1.0 - k))
        sd = _measured(implied, "linear_0_1")
        if not abs(sd / expected - 1.0) <= BINARY_WITHIN:
            raise ValueError(
                f"linear_0_1: declared standardised, its implied SD {sd:.4g} is "
                f"{abs(sd / expected - 1.0):.0%} from sqrt(k (1 - k)) = {expected:.4g} "
                f"(more than {BINARY_WITHIN:.0%}): not on its outcome's 0/1 scale"
            )
    return (divided_by or 1.0) / (k * (1.0 - k))


def _divide_sd(
    target: str, held: Mapping[str, str], _counts: Mapping[str, str], implied: ImpliedSd | None
) -> float:
    """``1 / s``, with ``s`` the implied SD as the row records it (`_sd_text`), so a later
    `undo_sd` is its exact inverse. Refused where a build divided already, where ``s`` is
    within `STANDARDISED_WITHIN` of 1 (nothing to undo), or where its dispersion fails the
    build's own check."""
    if target != StoredEffectScale.SD.value:
        raise ValueError(f"divide_sd gives sd only, not {target!r}")
    divided_by = _divided_by(held)
    if divided_by is not None:
        raise ValueError(f"divide_sd: its SE was divided by {divided_by:g} already")
    if not _undivided(held):
        raise ValueError(
            f"divide_sd: a {held.get('stored_effect_scale', '')!r} Analysis with "
            f"original_sd_method {held.get('original_sd_method', '')!r} is not one declared "
            "standardised"
        )
    sd = _measured(implied, "divide_sd")
    assert implied is not None
    if abs(sd - 1.0) <= STANDARDISED_WITHIN:
        raise ValueError(
            f"divide_sd: its implied SD {sd:.4g} is within {STANDARDISED_WITHIN:.0%} of 1: "
            "it is standardised already, and there is nothing to undo"
        )
    if not implied.dispersion <= DISPERSION_MAX:
        raise ValueError(
            f"divide_sd: its implied SD {sd:.4g} has dispersion {implied.dispersion:.4g}, "
            f"above the build's {DISPERSION_MAX}: the estimate is unstable"
        )
    return 1.0 / float(_sd_text(sd))


def _correct_sd(
    target: str, held: Mapping[str, str], _counts: Mapping[str, str], implied: ImpliedSd | None
) -> float:
    """``original_sd / (original_sd s)``, with ``s`` the SD the Analysis's cells imply at each
    one's own stored N and ``original_sd s`` as the row records it (`_sd_text`), so a later
    `undo_sd` divides by exactly what the SE then carries. Refused where ``s`` is within
    `CORRECTED_WITHIN` of 1 (nothing to correct) or its dispersion, in the trait's units as
    the build's check is, fails that check. Which Analyses can be measured so is judged
    before (`_unmeasurable`)."""
    if target != StoredEffectScale.SD.value:
        raise ValueError(f"correct_sd gives sd only, not {target!r}")
    divided_by = _divided_by(held)
    if divided_by is None or held.get("stored_effect_scale", "") != StoredEffectScale.SD.value:
        raise ValueError(
            f"correct_sd: a {held.get('stored_effect_scale', '')!r} Analysis with "
            f"original_sd_method {held.get('original_sd_method', '')!r} was not divided by "
            "an estimated SD"
        )
    sd = _measured(implied, "correct_sd", (
        f" with a minor allele frequency of at least {CORRECT_SD_MAF_MIN:.0%}"))
    assert implied is not None and implied.n is not None
    if abs(sd - 1.0) <= CORRECTED_WITHIN:
        raise ValueError(
            f"correct_sd: at each cell's own N its implied SD {sd:.4g} is within "
            f"{CORRECTED_WITHIN:.0%} of 1: the SD it was divided by stands, and there is "
            "nothing to correct"
        )
    dispersion = divided_by * implied.dispersion
    if not dispersion <= DISPERSION_MAX:
        raise ValueError(
            f"correct_sd: at each cell's own N its implied SD {sd:.4g} has dispersion "
            f"{dispersion:.4g} in the trait's units, above the build's {DISPERSION_MAX}: the "
            "estimate is unstable"
        )
    return divided_by / float(_sd_text(divided_by * sd))


def _corrected_columns(
    factor: float, held: Mapping[str, str], implied: ImpliedSd | None
) -> dict[str, str]:
    """What a build that estimated the SD at each variant's own N writes: the SD the SE now
    carries, and its dispersion in the trait's units. Its tier, and `sample_size`, stand."""
    assert implied is not None
    divided_by = float(held["original_sd"])
    return {"original_sd": _sd_text(divided_by / factor),
            "original_sd_dispersion": _sd_text(divided_by * implied.dispersion)}


def _measured(implied: ImpliedSd | None, basis: str, which: str = "") -> float:
    """The implied SD, refused where its cells were too few to give one."""
    if implied is None or not implied.cells >= MIN_IMPLIED_CELLS or not (
        math.isfinite(implied.sd) and implied.sd > 0
    ):
        cells = 0 if implied is None else implied.cells
        raise ValueError(
            f"{basis}: {cells} observed cells{which} give no implied SD "
            f"(at least {MIN_IMPLIED_CELLS} are needed)"
        )
    return implied.sd


def _sd_text(value: float) -> str:
    """An SD as `analyses.tsv` holds it: six significant figures, as published releases'
    estimated `original_sd` are."""
    return f"{value:.6g}"


def _estimated_columns(factor: float, implied: ImpliedSd | None) -> dict[str, str]:
    """What a build that estimated the SD writes: the SD the factor divides by, its tier
    and its dispersion."""
    assert implied is not None
    return {"original_sd": _sd_text(1.0 / factor), "original_sd_method": MEASURED_METHOD.value,
            "original_sd_dispersion": _sd_text(implied.dispersion)}


def _label_only(
    target: str, held: Mapping[str, str], _counts: Mapping[str, str],
    _implied: ImpliedSd | None,
) -> float:
    """1; refused for `source_units` where a build divided: those numbers are per SD."""
    if target == StoredEffectScale.SOURCE_UNITS.value and _divided_by(held) is not None:
        raise ValueError(
            f"label_only: its SE was divided by {_divided_by(held):g}, so it is not in its "
            "source's units: undo_sd gives those")
    return 1.0


def _undo_estimate(
    target: str, held: Mapping[str, str], _counts: Mapping[str, str], _implied: ImpliedSd | None
) -> float:
    """The SD a build estimated and divided an Analysis stored per SD by, undone: times it.
    Refused for an Analysis no build divided by an estimate (one the source gave its SD for
    is the study's own), and for a target other than `sd`: units as reported are another
    scale, which this basis does not write."""
    if target != StoredEffectScale.SD.value:
        raise ValueError(f"undo_estimate gives sd only, not {target!r}")
    method = held.get("original_sd_method", "")
    scale = held.get("stored_effect_scale", "")
    if scale != StoredEffectScale.SD.value or method not in _ESTIMATED:
        raise ValueError(
            f"undo_estimate: a {scale!r} Analysis with "
            f"original_sd_method {method!r} was not divided by an estimated SD"
        )
    divided_by = _divided_by(held)
    assert divided_by is not None
    return divided_by


def _keeps_scale(
    basis: Basis,
) -> Callable[[str, Mapping[str, str], Mapping[str, str], ImpliedSd | None], float]:
    """The factor of a basis that moves no cell: 1. The scale and the counts stand, which the
    row must restate."""

    def factor(
        target: str, held: Mapping[str, str], counts: Mapping[str, str],
        _implied: ImpliedSd | None,
    ) -> float:
        scale = held.get("stored_effect_scale", "")
        if target != scale:
            raise ValueError(
                f"{basis.value} keeps the scale: its stored_effect_scale is {scale!r}, not "
                f"{target!r}")
        for key in COUNT_COLUMNS:
            if counts[key] != held.get(key, ""):
                raise ValueError(
                    f"{basis.value} keeps the counts: the release holds {key} "
                    f"{held.get(key, '')!r}, not {counts[key]!r}")
        return 1.0

    return factor


#: What the stored SE is multiplied by, for each basis, from the target scale, the release's
#: own row, the counts and what its cells imply; ValueError where they contradict the basis.
_FACTOR: Mapping[
    Basis, Callable[[str, Mapping[str, str], Mapping[str, str], ImpliedSd | None], float]
] = {
    Basis.UNDO_SD: _undo_sd,
    Basis.LINEAR_0_1: _linear_0_1,
    Basis.LABEL_ONLY: _label_only,
    Basis.DIVIDE_SD: _divide_sd,
    Basis.CORRECT_SD: _correct_sd,
    Basis.UNDO_ESTIMATE: _undo_estimate,
    Basis.SAMPLE_SIZE_ONLY: _keeps_scale(Basis.SAMPLE_SIZE_ONLY),
    Basis.LABELS_ONLY: _keeps_scale(Basis.LABELS_ONLY),
}


def _divided_by(held: Mapping[str, str]) -> float | None:
    """The `original_sd` the build divided this Analysis's SE by; None where it divided by
    none (spec §7)."""
    if held.get("original_sd_method", "") not in {m.value for m in SD_RESCALING_METHODS}:
        return None
    try:
        sd = float(held.get("original_sd", ""))
    except ValueError:
        sd = math.nan
    if not (math.isfinite(sd) and sd > 0):
        raise ValueError(f"original_sd {held.get('original_sd', '')!r} is no SD to undo")
    return sd


def _scale_columns(target: str, held: Mapping[str, str]) -> dict[str, str]:
    """The scale columns a build would have written for ``target``: a log scale has no
    phenotype SD, SD Units that nothing divided arrived so, and source units are a trait's
    whose SD is not known, in the `effect_unit` ``held`` then has. A log scale's sample size
    is of cases and controls where their counts are known."""
    columns = {
        "stored_effect_scale": target, "original_effect_scale": target,
        "original_sd": "", "original_sd_dispersion": "",
        "original_sd_method": OriginalSdMethod.BINARY_TRAIT.value,
    }  # fmt: skip
    if target == StoredEffectScale.SD.value:
        return {**columns, "original_sd_method": OriginalSdMethod.DECLARED_STANDARDISED.value}
    if target == StoredEffectScale.SOURCE_UNITS.value:
        return {**columns, "original_effect_scale": held.get(EFFECT_UNIT, ""),
                "original_sd_method": OriginalSdMethod.UNAVAILABLE.value}
    counted = any(held.get(key, "") for key in COUNT_COLUMNS)
    if counted and held.get("sample_size_kind", "") in ("", SampleSizeKind.TOTAL.value):
        columns["sample_size_kind"] = SampleSizeKind.CASE_CONTROL.value
    return columns


# ── Every stored SE, found and placed by its layout ───────────────────────────


class Layout(StrEnum):
    """How an `se` array says which Analysis an element is."""

    GRID = "grid"  # [variant, analysis]: the Dense plane
    ROWS = "rows"  # [analysis, variant]: an Indexed Variant Subset
    SEGMENTS = "segments"  # 1-D, each Analysis's run by the sibling `offsets`: the Overflow
    LISTED = "listed"  # 1-D, each element's Analysis in the sibling `analysis_index`
    #: A residual plane's exact SEs, each at the flat position its sibling
    #: `se_exception_index` gives in the plane's codes, placed by that plane's layout.
    EXCEPTIONS = "exceptions"
    #: A residual plane's `(n_analyses, 2)` model of `log(se)`: an Analysis's intercept moves
    #: by `log(factor)`, so every cell the plane predicts decodes times the factor.
    COEFFICIENTS = "coefficients"


@dataclass(frozen=True)
class SeArray:
    """One stored SE array: its Zarr group, its path there, and its layout."""

    group: str  # relative to the release
    path: str  # within the group
    layout: Layout
    shape: tuple[int, ...]
    unit: tuple[int, ...]  # what is written whole: a shard, or a chunk where unsharded
    itemsize: int
    #: For an exception table: its plane's codes (`se`), their layout and shape.
    plane: str = ""
    plane_layout: Layout | None = None
    plane_shape: tuple[int, ...] = ()

    @property
    def files(self) -> str:
        """The pattern of the files a rescale may write."""
        return f"{self.group}/{self.path}/c/*"

    def sibling(self, name: str) -> str:
        return f"{self.path.rpartition('/')[0]}/{name}".lstrip("/")


def se_arrays(release: Path) -> list[SeArray]:
    """Every array of ``release`` a factor is applied to (a floating-point SE, a residual
    plane's exceptions and coefficients), or a refusal where an SE is stored in a way a
    factor cannot be applied to. A residual plane's codes are not listed: they do not
    change."""
    found: list[SeArray] = []
    unknown: list[str] = []
    for group_dir in sorted(path for path in release.rglob("data.zarr") if path.is_dir()):
        placed, strange = _group_arrays(group_dir.relative_to(release).as_posix(), group_dir)
        found.extend(placed)
        unknown.extend(strange)
    if unknown:
        raise EffectRescaleRefusal(
            f"{release} stores an SE in {', '.join(unknown)}, which {OPERATION} cannot rescale "
            "in place (it rescales floating-point SE and int8_residual planes only)"
        )
    if not found:
        raise EffectRescaleRefusal(f"{release} stores no SE")
    return found


def _group_arrays(name: str, group_dir: Path) -> tuple[list[SeArray], list[str]]:
    """One Zarr group's arrays a factor is applied to, and its SE arrays this command does
    not know."""
    group = open_group(group_dir)
    found: list[SeArray] = []
    unknown: list[str] = []
    for path in _se_paths(group_dir):
        placed, known = _any_placed(name, path, group)
        found.extend([] if placed is None else [placed])
        unknown.extend([] if known else [f"{name}/{path}"])
    return found, unknown


def _any_placed(name: str, path: str, group: Any) -> tuple[SeArray | None, bool]:
    """The array at ``path`` a factor is applied to, if any, and whether it is one this
    command knows: a floating-point SE, or a residual plane's."""
    if _residual_part(path, group):
        return _residual_placed(name, path, group), True
    placed = _placed(name, path, group)
    return placed, placed is not None


def _se_paths(group_dir: Path) -> Iterator[str]:
    """Every array of a Zarr group whose name says it holds an SE, or a beta, which no
    release stores: `se`, and a residual plane's `se_*`."""
    for meta in sorted(group_dir.rglob("zarr.json")):
        leaf = meta.parent.name
        if leaf not in ("se", "beta") and not leaf.startswith("se_"):
            continue
        if json.loads(meta.read_text(encoding="utf-8")).get("node_type") == "array":
            yield meta.parent.relative_to(group_dir).as_posix()


#: A residual plane's arrays, by their leaf name.
_RESIDUAL_LEAVES = ("se", "se_coefficients", "se_exception_index", "se_exception_value")


def _residual_part(path: str, group: Any) -> bool:
    """Whether ``path`` is one of a residual plane's arrays: an `int8` `se` with its
    coefficients beside it or in the component's Overflow above it (the Overflow by variant
    decodes with the Overflow's), or that plane's coefficients or exception table."""
    parent, _, leaf = path.rpartition("/")
    if leaf not in _RESIDUAL_LEAVES:
        return False
    plane = f"{parent}/se".lstrip("/")
    return (plane in group and group[plane].dtype == np.int8
            and _coefficients_of(parent, group) is not None)


def _coefficients_of(parent: str, group: Any) -> str | None:
    """The coefficients a residual plane in ``parent`` decodes with: its own, or the
    nearest above it."""
    while True:
        path = f"{parent}/se_coefficients".lstrip("/")
        if path in group:
            return path
        if not parent:
            return None
        parent = parent.rpartition("/")[0]


def _residual_placed(name: str, path: str, group: Any) -> SeArray | None:
    """A residual plane's array a factor is applied to, with its layout; None for its codes
    and its exception positions, which do not change."""
    parent, _, leaf = path.rpartition("/")
    if leaf in ("se", "se_exception_index"):
        return None
    array = group[path]
    unit = tuple(map(int, array.shards or array.chunks))
    if leaf == "se_coefficients":
        return SeArray(name, path, Layout.COEFFICIENTS, tuple(map(int, array.shape)), unit,
                       int(array.dtype.itemsize))
    plane = f"{parent}/se".lstrip("/")
    layout = _layout_of(plane, group)
    if layout is None or array.dtype != np.float32:
        raise EffectRescaleRefusal(f"{name}/{path}: a residual exception table {OPERATION} "
                                   "cannot place")
    return SeArray(name, path, Layout.EXCEPTIONS, tuple(map(int, array.shape)), unit, 4,
                   plane=plane, plane_layout=layout,
                   plane_shape=tuple(map(int, group[plane].shape)))


def _placed(name: str, path: str, group: Any) -> SeArray | None:
    """The array at ``path``, with its layout; None where it is not one a factor applies to."""
    array = group[path]
    layout = _layout_of(path, group)
    if path.rpartition("/")[2] != "se" or layout is None or array.dtype.kind != "f":
        return None
    return SeArray(name, path, layout, tuple(map(int, array.shape)),
                   tuple(map(int, array.shards or array.chunks)), int(array.dtype.itemsize))


def _layout_of(path: str, group: Any) -> Layout | None:
    parent, ndim = path.rpartition("/")[0], group[path].ndim
    if ndim == 2:
        if not parent:
            return Layout.GRID
        return Layout.ROWS if parent.startswith("indexed_subsets/") else None
    # The Overflow by variant carries both; `analysis_index` is what names its elements.
    if f"{parent}/analysis_index" in group:
        return Layout.LISTED
    return Layout.SEGMENTS if f"{parent}/offsets" in group else None


@dataclass(frozen=True)
class Written:
    """What one unit's rescale did."""

    array: int
    cells: int
    bytes_read: int
    #: By `analysis_index`, how many rescaled SEs the plane cannot hold as the stored one was
    #: held.
    lost: Mapping[int, int] = field(default_factory=dict)


@dataclass(frozen=True)
class _Work:
    """What every worker holds: the staged release, its SE arrays, the element type its SEs
    are rounded in, and each rescaled Analysis's factor by `analysis_index`."""

    staged: Path
    arrays: Sequence[SeArray]
    rounded_as: np.dtype
    factors: Mapping[int, float]

    def by_index(self, n_analyses: int) -> np.ndarray:
        out = np.ones(n_analyses, dtype=np.float64)
        out[list(self.factors)] = list(self.factors.values())
        return out


Unit = tuple[int, tuple[tuple[int, int], ...]]
Span = tuple[int, int]


def _units(work: _Work) -> Iterator[Unit]:
    """Each array's write units that can hold a rescaled Analysis: by column or row where the
    layout says so, by the Overflow's offsets, and every unit of a listed array."""
    for number, array in enumerate(work.arrays):
        # Coefficients are moved by the parent, a row per Analysis (`_move_intercepts`).
        if array.layout is not Layout.COEFFICIENTS:
            for region in product(*_unit_spans(work, array)):
                yield number, region


def _unit_spans(work: _Work, array: SeArray) -> list[list[Span]]:
    """Each axis's units of ``array``, cut to those holding a rescaled Analysis on the axis
    that places Analyses; every unit of an array whose elements name their own."""
    spans = [_spans(*axis) for axis in zip(array.shape, array.unit, strict=True)]
    if array.layout in (Layout.LISTED, Layout.EXCEPTIONS):
        return spans
    axis = 1 if array.layout is Layout.GRID else 0
    starts, stops = _held_ranges(work, array)
    spans[axis] = [span for span in spans[axis] if _touches(span, starts, stops)]
    return spans


def _spans(size: int, step: int) -> list[Span]:
    return [(lo, min(lo + step, size)) for lo in range(0, size, max(step, 1))]


def _held_ranges(work: _Work, array: SeArray) -> tuple[np.ndarray, np.ndarray]:
    """Where each rescaled Analysis's elements lie along the axis that places Analyses."""
    indices = np.asarray(sorted(work.factors))
    if array.layout is Layout.SEGMENTS:
        offsets = _offsets(work, array)
        return offsets[indices], offsets[indices + 1]
    return indices, indices + 1


def _touches(span: Span, starts: np.ndarray, stops: np.ndarray) -> bool:
    """Whether any non-empty range meets ``span``."""
    return bool(np.any((starts < span[1]) & (stops > span[0]) & (stops > starts)))


def _offsets(work: _Work, array: SeArray) -> np.ndarray:
    group = open_group(work.staged / array.group)
    return np.asarray(group[array.sibling("offsets")][:], dtype=np.int64)


def _rescale_unit(work: _Work, unit: Unit) -> Written:
    """One unit read, its rescaled Analyses' SEs multiplied, written whole and read back."""
    number, region = unit
    array = work.arrays[number]
    selection = tuple(slice(lo, hi) for lo, hi in region)
    group = open_group_for_write(work.staged / array.group, mode="a")
    se = group[array.path]
    block = np.asarray(se[selection])
    done = Written(number, 0, block.nbytes)
    cells, lost = _apply(work, array, group, region, block)
    if lost:
        return replace(done, lost=lost)
    if not cells:
        return done
    require_whole_shard_write(se, selection)
    se[selection] = block
    back = np.asarray(se[selection])
    if not np.array_equal(_bits(back), _bits(block)):
        raise EffectRescaleRefusal(f"{array.group}/{array.path} {region}: read back otherwise")
    return replace(done, cells=cells)


def _bits(block: np.ndarray) -> np.ndarray:
    """The block's bytes as integers, so a NaN equals itself."""
    return np.ascontiguousarray(block).view(f"u{block.dtype.itemsize}")


def _apply(
    work: _Work, array: SeArray, group: Any, region: tuple[tuple[int, int], ...],
    block: np.ndarray,
) -> tuple[int, dict[int, int]]:
    """Rescale ``block`` in place; the cells rescaled, and by Analysis those the plane cannot
    hold."""
    cells = 0
    lost: dict[int, int] = {}
    for where, named, factor in _places(work, array, group, region):
        stored = block[where]
        new, bad = rescaled(stored, factor, work.rounded_as)
        block[where] = new
        cells += int(np.count_nonzero(~np.isnan(stored)))
        if bad.any():
            whose = np.broadcast_to(named, stored.shape)[bad]
            for index, count in zip(*np.unique(whose, return_counts=True), strict=True):
                lost[int(index)] = lost.get(int(index), 0) + int(count)
    return cells, lost


Place = tuple[Any, Any, Any]


def _places(
    work: _Work, array: SeArray, group: Any, region: tuple[Span, ...]
) -> Iterator[Place]:
    """The elements of a unit to rescale, as an index into it, with the `analysis_index` and
    the factor of each (both broadcast to the elements)."""
    if array.layout is Layout.SEGMENTS:
        return _segment_places(work, group[array.sibling("offsets")], region[0])
    if array.layout is Layout.LISTED:
        return _listed_places(work, group[array.sibling("analysis_index")], region[0])
    if array.layout is Layout.EXCEPTIONS:
        return _exception_places(work, array, group, region[0])
    return _grid_places(work, 1 if array.layout is Layout.GRID else 0, region)


#: Exception positions placed at a time: a unit is one shard of the table, which on
#: OGS-00009 is all 494,694,278 of its entries, so its positions are read a piece at a time
#: beside the values (held whole, as the shard is written whole).
_EXCEPTION_PIECE = 4_000_000


def _exception_places(
    work: _Work, array: SeArray, group: Any, span: Span
) -> Iterator[Place]:
    """Each exception of a rescaled Analysis in ``span``: its Analysis is its position's
    place in the plane, by the plane's layout."""
    positions = group[array.sibling("se_exception_index")]
    owner = _position_owner(work, array, group)
    for lo in range(span[0], span[1], _EXCEPTION_PIECE):
        hi = min(lo + _EXCEPTION_PIECE, span[1])
        named = owner(np.asarray(positions[lo:hi], dtype=np.int64))
        here = np.isin(named, list(work.factors))
        if here.any():
            by_index = work.by_index(max(int(named.max()), *work.factors) + 1)
            yield np.flatnonzero(here) + (lo - span[0]), named[here], by_index[named[here]]


def _position_owner(
    work: _Work, array: SeArray, group: Any
) -> Callable[[np.ndarray], np.ndarray]:
    """The `analysis_index` of a flat position in ``array``'s plane."""
    layout, shape = array.plane_layout, array.plane_shape
    if layout is Layout.GRID:
        return lambda positions: positions % shape[1]
    if layout is Layout.ROWS:
        return lambda positions: positions // shape[1]
    parent = array.plane.rpartition("/")[0]
    if layout is Layout.SEGMENTS:
        offsets = np.asarray(group[f"{parent}/offsets".lstrip("/")][:], dtype=np.int64)
        return lambda positions: np.searchsorted(offsets, positions, side="right") - 1
    listed = group[f"{parent}/analysis_index".lstrip("/")]

    def owner(positions: np.ndarray) -> np.ndarray:
        if not len(positions):
            return positions
        lo, hi = int(positions.min()), int(positions.max()) + 1
        found: np.ndarray = np.asarray(listed[lo:hi], dtype=np.int64)[positions - lo]
        return found

    return owner


def _segment_places(work: _Work, offsets: Any, span: Span) -> Iterator[Place]:
    bounds, (lo, hi) = np.asarray(offsets[:], dtype=np.int64), span
    for index, factor in work.factors.items():
        start, stop = max(int(bounds[index]), lo), min(int(bounds[index + 1]), hi)
        if start < stop:
            yield slice(start - lo, stop - lo), index, factor


def _listed_places(work: _Work, analysis_index: Any, span: Span) -> Iterator[Place]:
    named = np.asarray(analysis_index[span[0]:span[1]])
    here = np.isin(named, list(work.factors))
    if here.any():
        by_index = work.by_index(max(int(named.max()), *work.factors) + 1)
        yield here, named[here], by_index[named[here]]


def _grid_places(work: _Work, axis: int, region: tuple[Span, ...]) -> Iterator[Place]:
    lo, hi = region[axis]
    held = np.asarray([index for index in work.factors if lo <= index < hi])
    factors = np.asarray([work.factors[int(index)] for index in held])
    if axis:
        yield (slice(None), held - lo), held, factors
    else:
        yield (held - lo,), held[:, None], factors[:, None]


def rescaled(
    stored: np.ndarray, factor: Any, rounded_as: np.dtype
) -> tuple[np.ndarray, np.ndarray]:
    """``stored`` SEs times ``factor``, rounded once as the SE plane holds them, and a mask of
    those it cannot hold as the stored one was held: no longer finite, above the format's
    `SE_FLOAT16_MAX` (65,504, which a `float32` exception or tier would otherwise carry), 0,
    or below the type's normal range where the stored SE was within it.

    A Top-Hit tier holds each SE as `float32`, at the plane's own value; rounding it as the
    plane does keeps the copies equal, so a tier SE that is not a plane value is refused."""
    wide = stored.astype(np.float64)
    with np.errstate(over="ignore", under="ignore"):
        new = (wide * factor).astype(rounded_as).astype(stored.dtype)
        off_plane = stored.astype(rounded_as).astype(np.float64) != wide
    tiny = float(np.finfo(rounded_as).tiny)
    held = np.isfinite(wide) & (wide > 0)
    beyond = ~np.isfinite(new) | (new > SE_FLOAT16_MAX) | (new == 0)
    bad = held & (beyond | ((new < tiny) & (wide >= tiny)) | off_plane)
    return new, bad


# ── The run ───────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class RescaleRun:
    """What one run did, for the CLI."""

    store: str
    destination: str
    analyses: list[Rescale]
    seconds: float = 0.0
    recovered: str | None = None
    release_id: str | None = None
    #: Per SE array: its path, layout, cells rescaled and units read.
    arrays: list[dict[str, Any]] = field(default_factory=list)
    bytes_read: int = 0
    copy: dict[str, Any] = field(default_factory=dict)
    peak_rss_bytes: int = 0

    def as_dict(self) -> dict[str, Any]:
        analyses = [
            {"analysis_id": a.analysis_id, "basis": a.basis.value, "factor": a.factor,
             "from": dict(a.before), "to": dict(a.after),
             **_measurements(a.implied),
             **{key: value or None for key, value in {
                 STORED_N_EVIDENCE: a.stored_n_evidence, TYPED_N: a.typed_n, **a.stated()}.items()}}
            for a in self.analyses
        ]
        return {**vars(self), "seconds": round(self.seconds, 3), "analyses": analyses}


def _measurements(implied: ImpliedSd | None) -> dict[str, Any]:
    """A planned Analysis's measurements as `--plan` reports them, None where not taken."""
    def given(found: ImpliedSd | None) -> dict[str, Any] | None:
        return None if found is None else found.as_dict()

    return {IMPLIED_KEY: given(implied),
            IMPLIED_AT_KEY: given(implied and implied.at_sample_size),
            IMPLIED_ALL_KEY: given(implied and implied.all_frequencies)}


def rescale_effects(
    store_path: str | Path, table: str | Path, *, into: str | Path | None = None,
    n_workers: int = 1, plan_only: bool = False,
) -> RescaleRun:
    """Rescale the Analyses ``table`` names in the release at ``store_path`` (module
    docstring). ``into`` writes the corrected copy there and swaps nothing; ``plan_only``
    computes every factor, measures every implied SD a basis reads, and finds every SE
    array, and writes nothing. ``n_workers`` serves both the measuring and the writing."""
    started = time.perf_counter()
    source = Path(store_path).resolve()
    target = source if into is None else Path(into).resolve()
    if plan_only:
        run = _planned(source, target, Path(table), n_workers).run
    else:
        try:
            run = _settle_and_write(source, target, Path(table), n_workers)
        except ReleaseSwapRefusal as exc:  # another run holds it, or a state none leaves
            raise EffectRescaleRefusal(str(exc)) from exc
    return replace(run, seconds=time.perf_counter() - started,
                   peak_rss_bytes=release_edit.peak_rss())


def _settle_and_write(source: Path, target: Path, table: Path, n_workers: int) -> RescaleRun:
    """One run, holding its destination from settling what the last left to publishing
    (`held_for_run`): a second run to the same destination is refused while it holds it."""
    swap = ReleaseSwap(target, OPERATION)
    _refuse_a_source_the_swap_owns(source, swap)
    with held_for_run(swap) as lock:
        landed = target.exists() and swap.backup.exists() and not swap.staged.exists()
        recovered = _recovered(swap, lock, in_place=target == source)
        if landed and target == source:
            # The last run died after its swap, before removing the original: it is done.
            return RescaleRun(str(source), str(target), [], recovered=recovered)
        if target != source and target.exists():
            raise EffectRescaleRefusal(f"--into {target} exists; nothing was written")
        planned = _planned(source, target, table, n_workers)
        release_edit.refuse_stale_beside(target, swap, EffectRescaleRefusal,
                                         also_owned=[swap.lock.name])
        return replace(_publish(planned, swap, n_workers, lock), recovered=recovered)


def _refuse_a_source_the_swap_owns(source: Path, swap: ReleaseSwap) -> None:
    """A source at the path a run stages, backs up or locks at would be settled, renamed or
    removed as the run's own: it is refused, with nothing touched."""
    if source.resolve() in {path.resolve() for path in (*swap.owned(), swap.lock)}:
        raise EffectRescaleRefusal(
            f"{source} is where {OPERATION} stages or keeps a copy of {swap.release}; give "
            "a release at another path"
        )


def _recovered(swap: ReleaseSwap, lock: RunLock, *, in_place: bool) -> str | None:
    """What an interrupted run left, settled, where the lock's file proves a run of this
    command left it (`RunLock.inherited`); a stage or backup nothing proves is refused.
    `--into` publishes a staged copy where nothing lay: a run that died before publishing
    leaves the copy alone, which the swap's recovery, expecting an original, refuses."""
    found = lock.leftovers()
    if found and not lock.inherited:
        raise EffectRescaleRefusal(
            f"{', '.join(str(path) for path in found)}: nothing records that {OPERATION} "
            "made it, so it is not removed; inspect it and remove it"
        )
    recovered = (recover_interrupted_release_swap if in_place else recover_interrupted_publish)(
        swap)
    lock.settled()
    if recovered:
        log.warning("%s", recovered)
    return recovered


@dataclass(frozen=True)
class _Planned:
    """A run judged and not yet written: its report so far, the SE arrays, and the lines the
    release already records."""

    run: RescaleRun
    arrays: list[SeArray]
    lines: list[Mapping[str, Any]]


def _planned(source: Path, target: Path, table: Path, n_workers: int = 1) -> _Planned:
    """Everything the command refuses before it writes."""
    if not (source / "manifest.json").is_file():
        raise EffectRescaleRefusal(f"{source} is not a Store Release")
    release = open_store(source)
    lines = _recorded_lines(source, release.manifest.provenance.get(RECORD))
    held = read_analyses(release.analyses_path).rows
    rows, history = read_table(table), _history(lines)
    blocked = _blocked(rows, held, history)
    arrays = se_arrays(source)
    plans, faults = plan_rescales(
        rows, held, history, *_measure(source, release.manifest.provenance, held, rows,
                                       blocked, n_workers))
    faults += _beyond_the_bound(source, arrays, plans, n_workers)
    if faults:
        raise EffectRescaleRefusal("; ".join(faults))
    _require_readable(source, lines, plans)
    stale = [fault for holder in _subset_holders(source)
             for fault in subset_identity_mismatches(holder)]
    if stale:
        raise EffectRescaleRefusal(f"{source}: {'; '.join(stale)}; rebuild or remove it first")
    listed = [{"array": f"{a.group}/{a.path}", "layout": a.layout.value} for a in arrays]
    return _Planned(RescaleRun(str(source), str(target), plans, arrays=listed), arrays, lines)


def _require_readable(
    source: Path, lines: Sequence[Mapping[str, Any]], plans: Sequence[Rescale]
) -> None:
    """The record the run would write, held to `record_faults` before any cell is written: a
    release whose record no later run or splice could read is never published."""
    would = {"command": COMMAND,
             "analyses": [*lines, *(plan.record(datetime.now(UTC).isoformat()) for plan in plans)]}
    wrong = record_faults(would)
    if wrong:
        raise EffectRescaleRefusal(
            f"{source}: the record it would write is not one it reads back: {'; '.join(wrong)}")


def _blocked(
    rows: Sequence[Mapping[str, str]], held: Sequence[Mapping[str, str]],
    history: Mapping[str, Sequence[Mapping[str, Any]]],
) -> set[str]:
    """The Analyses whose row is refused before it is judged (`_unplannable`): not measured."""
    by_id = {row["analysis_id"]: row for row in held}
    return {row["analysis_id"] for row in rows if row["analysis_id"] not in by_id
            or _history_fault(row["analysis_id"], row, by_id[row["analysis_id"]],
                              history.get(row["analysis_id"], ())) is not None}


def _measure(
    source: Path, provenance: Mapping[str, Any], held: Sequence[Mapping[str, str]],
    rows: Sequence[Mapping[str, str]], blocked: set[str], n_workers: int,
) -> tuple[dict[str, ImpliedSd], dict[str, str], Mapping[str, str] | None]:
    """The implied SD of each Analysis whose basis reads it (`to_measure`) and whose row its
    history does not refuse (``blocked``), at the N it ends with, or a `correct_sd` or
    `undo_estimate` row's at each cell's own stored N or one N typed, in one read of a
    sample of the grid (`store.implied_sd`); for each that cannot be measured, why
    (`_unmeasurable`), which is judged with every other row; and the panel the release was
    completed on, whose frequencies an Analysis that reported none holds."""
    stored = _StoredN(grid_n_analyses(source), _opted_out(provenance), _panel(provenance))
    measuring = _measurable([aid for aid in to_measure(rows, held) if aid not in blocked],
                            held, {row["analysis_id"]: row for row in rows}, stored)
    sizes, unmeasured, own_n, typed = measuring
    if not sizes:
        return {}, unmeasured, stored.panel
    try:
        found = measure_implied_sds(source, sizes, n_workers, own_n=own_n, typed_n=typed,
                                    maf_min=CORRECT_SD_MAF_MIN)
    except NoGrid as exc:  # each Analysis it would measure, named with the other faults
        return {}, {**unmeasured, **_named(held, sizes, exc.reason)}, stored.panel
    except ImpliedSdRefusal as exc:
        raise EffectRescaleRefusal(str(exc)) from exc
    return ({held[index]["analysis_id"]: implied for index, implied in found.items()},
            unmeasured, stored.panel)


def _named(held: Sequence[Mapping[str, str]], indices: Iterable[int], why: str) -> dict[str, str]:
    """One reason, by the id of each Analysis ``indices`` names."""
    return {held[index]["analysis_id"]: why for index in indices}


@dataclass(frozen=True)
class _StoredN:
    """What a release keeps of its Analyses' per-variant N: the Analyses its grid holds a
    column of (None for a layout with no grid, which `NoGrid` refuses by name), and the
    reason each Analysis's N column was opted out (ADR 0117 decision 6); and the panel it
    was completed on, whose frequencies a study that reported none holds (`_panel`)."""

    grid: frozenset[int] | None
    opted_out: Mapping[str, str]
    panel: Mapping[str, str] | None = None


def _panel(provenance: Mapping[str, Any]) -> dict[str, str] | None:
    """The LD panel a release was completed on, its id and ancestry
    (`provenance.completion`), or None where it records no such panel: the panel whose
    frequencies a build gives an Analysis that reported none (ADR 0123)."""
    completion = provenance.get("completion") or {}
    found = {"ld_panel_id": completion.get("ld_panel_id"), "ancestry": completion.get("ancestry")}
    if not all(isinstance(value, str) and value for value in found.values()):
        return None
    return {key: str(value) for key, value in found.items()}


def _opted_out(provenance: Mapping[str, Any]) -> dict[str, str]:
    """`provenance.sample_size.excluded`, by Analysis: why its N column is not one."""
    block = provenance.get("sample_size") or {}
    return {str(entry["analysis_id"]): str(entry.get("reason", ""))
            for entry in block.get("excluded") or ()}


def _measurable(
    ids: Sequence[str], held: Sequence[Mapping[str, str]],
    given: Mapping[str, Mapping[str, str]], stored: _StoredN,
) -> tuple[dict[int, float], dict[str, str], list[int], dict[int, int]]:
    """Of ``ids``, by `analysis_index`: the N each that can be measured is measured at (the
    N its table row, ``given``, ends with: a `correct_sd` row's recorded one), and why each
    other cannot; those measured at each cell's own stored N, which ``stored`` says whether
    the release keeps; and those at one N, with it. A `correct_sd` row is measured at its
    own stored N, or at the N its row types where the release keeps none; an `undo_estimate`
    row at its own stored N where the release keeps one, else at the N it ends with, each
    above `CORRECT_SD_MAF_MIN` as the build's estimate at the right N would be."""
    by_id = {row["analysis_id"]: (index, row) for index, row in enumerate(held)}
    sizes, unmeasured, own, typed = {}, {}, [], {}
    for aid in ids:
        (index, row), mine = by_id[aid], given[aid]
        correcting = mine["basis"] == Basis.CORRECT_SD.value
        n = _sample_size(row) if correcting else _measuring_n(mine, row)
        why = _why_unmeasurable(index, row, mine, stored, n)
        if why is not None:
            unmeasured[aid] = why
            continue
        sizes[index] = n
        if mine["basis"] in _AT_ONE_OR_OWN_N:
            at = _measured_at(index, row, mine, stored, n)
            if at is None:
                own.append(index)
            else:
                typed[index] = at
    return sizes, unmeasured, own, typed


#: The bases measured above the frequency floor at each cell's own N or at one whole N; any
#: other basis that reads its cells is measured at its `sample_size`, over every frequency.
_AT_ONE_OR_OWN_N = frozenset({Basis.CORRECT_SD.value, Basis.UNDO_ESTIMATE.value})


def _why_unmeasurable(
    index: int, row: Mapping[str, str], given: Mapping[str, str], stored: _StoredN, n: float
) -> str | None:
    """Why an Analysis cannot be measured for its row (``given``) at ``n``, or None."""
    basis = given["basis"]
    why = _unmeasurable(row, n, panels_allowed=basis in (
        Basis.CORRECT_SD.value, Basis.UNDO_ESTIMATE.value))
    if why is None and basis == Basis.CORRECT_SD.value:
        why = _no_stored_n(index, row, stored, given)
    if why is None and basis == Basis.UNDO_ESTIMATE.value:
        why = _interaction(row) or _no_one_n(index, row, stored, n)
    return why


def _no_one_n(index: int, row: Mapping[str, str], stored: _StoredN, n: float) -> str | None:
    """Why an `undo_estimate` row of an Analysis without per-variant N has no one N to be
    measured at, or None: a recorded N that is no whole number of people."""
    if _keeps_n(index, row, stored) or float(n).is_integer():
        return None
    return (
        f"its sample_size {row.get('sample_size', '')!r} is no whole number of people: without "
        f"per-variant N its cells are measured at one N, which its row may record ({SAMPLE_SIZE})"
    )


def _measured_at(
    index: int, row: Mapping[str, str], given: Mapping[str, str], stored: _StoredN, n: float
) -> int | None:
    """How a `correct_sd` or `undo_estimate` row's Analysis is measured: None at each cell's
    own stored N, else the one whole N it gives (`_no_one_n` refuses an `undo_estimate` row
    without one)."""
    if given["basis"] == Basis.CORRECT_SD.value:
        return int(given[TYPED_N]) if given.get(TYPED_N, "") else None
    return None if _keeps_n(index, row, stored) else int(n)


def _measuring_n(given: Mapping[str, str], row: Mapping[str, str]) -> float:
    """The N a row ends with: the whole `sample_size` it records, else the release's."""
    new = given.get(SAMPLE_SIZE, "")
    return float(new) if _WHOLE.fullmatch(new) else _sample_size(row)


def _keeps_n(index: int, row: Mapping[str, str], stored: _StoredN) -> bool:
    """Whether the release keeps an Analysis's N per variant: a column of its grid, not
    opted out (ADR 0117 decision 6)."""
    return row["analysis_id"] not in stored.opted_out and (
        stored.grid is None or index in stored.grid)


def _interaction(row: Mapping[str, str]) -> str | None:
    """Why an Analysis's cells are no evidence of its trait's SD, or None: an interaction or
    joint test, by its `effect_type` or its label, whose SE depends on how common the
    exposure is too."""
    if row.get(EFFECT_TYPE, "") not in ("", EffectType.ADDITIVE.value):
        return (
            f"its {EFFECT_TYPE} is {row[EFFECT_TYPE]!r}: its SE depends on how common the "
            "exposure is too, so the SD its cells imply is no evidence of the trait's"
        )
    if _SAYS_INTERACTION.search(row.get("analysis_label", "")):
        return (
            f"its analysis_label {row.get('analysis_label', '')!r} names an interaction or "
            "joint test: its SE depends on how common the exposure is too, so the SD its cells "
            "imply is no evidence of the trait's"
        )
    return None


def _no_stored_n(
    index: int, row: Mapping[str, str], stored: _StoredN, given: Mapping[str, str]
) -> str | None:
    """Why a `correct_sd` row (``given``, the table's) cannot be measured at its Analysis's
    own stored N (``row``, the release's), or at the N it types, or None: an SD no build
    estimated from its source's frequencies, an interaction test, or an N that is not there
    to measure by (`_no_n_to_measure_by`)."""
    method = row.get("original_sd_method", "")
    if method == OriginalSdMethod.ESTIMATED_FROM_REFERENCE_MAF.value:
        why = _no_panel(row, given.get(STORED_N_EVIDENCE, ""), stored.panel)
        if why is not None:
            return why
    elif method != OriginalSdMethod.ESTIMATED_FROM_SOURCE_MAF.value:
        return (
            f"its original_sd_method {method!r} is no SD estimated from its source's allele "
            "frequencies: correct_sd corrects such an estimate only"
        )
    elif _is_panels(row):
        return (
            f"its {EAF_SOURCE} is {EafSource.REFERENCE_PANEL.value} and its original_sd_method "
            f"{method!r}: the release says its SD came from frequencies its cells do not hold"
        )
    return _interaction(row) or _no_n_to_measure_by(index, row, stored, given)


def _no_n_to_measure_by(
    index: int, row: Mapping[str, str], stored: _StoredN, given: Mapping[str, str]
) -> str | None:
    """Why a `correct_sd` row has no N to measure by, or None. Without a typed N: an N column
    opted out, or none kept per variant. With one: a typed N that is no whole number, an
    Analysis whose per-variant N the release keeps, by which it is measured instead, or an N
    its evidence does not state or its release contradicts (`_no_typed_n`)."""
    keeps = row["analysis_id"] not in stored.opted_out and (
        stored.grid is None or index in stored.grid)
    typed = given.get(TYPED_N, "")
    if typed:
        if not _WHOLE.fullmatch(typed):
            return f"the table's {TYPED_N} {typed!r} is no whole number of people"
        if keeps:
            return (
                f"the release holds per-variant N for it: the table's {TYPED_N} {typed} is "
                "for an Analysis it keeps none for, and this one is measured at its own"
            )
        return _no_typed_n(int(typed), given.get(STORED_N_EVIDENCE, ""), row)
    if row["analysis_id"] in stored.opted_out:
        return (
            f"its N column was opted out ({stored.opted_out[row['analysis_id']]}): it holds no "
            f"N to measure by, unless the table types its {TYPED_N}"
        )
    if not keeps:
        return (
            "the release holds no per-variant N for it (sample_size_scope "
            f"{row.get('sample_size_scope', '')!r}): there is no N but the recorded one, "
            f"unless the table types its {TYPED_N}"
        )
    return None


def _no_panel(row: Mapping[str, str], evidence: str, panel: Mapping[str, str] | None) -> str | None:
    """Why a `correct_sd` row whose SD a build estimated from a panel's frequencies cannot be
    measured from the cells that hold them, or None. Its `eaf` cells must be the panel's
    (`eaf_source`), the release must record the panel it was completed on, of the study's
    assigned ancestry, and the row's evidence must name that panel and ancestry: the
    orchestrator's ruling of 28 December 2026 (ADR 0122 decision 28). How flat the SD is
    across frequency bands is judged once it is measured (`_require_flat`)."""
    method = row.get("original_sd_method", "")
    if not _is_panels(row):
        return (
            f"its original_sd_method {method!r} is an SD estimated from a panel's frequencies, "
            f"but its {EAF_SOURCE} is not {EafSource.REFERENCE_PANEL.value}: its cells do not "
            "hold the frequencies that SD was estimated from"
        )
    if panel is None:
        return (
            "its frequencies are a panel's, and the release records no panel it was completed "
            "on (provenance.completion's ld_panel_id and ancestry) to judge them by"
        )
    ancestry = row.get("assigned_ancestry", "")
    if ancestry != panel["ancestry"]:
        return (
            f"its frequencies are {panel['ld_panel_id']}'s, of {panel['ancestry']} ancestry, "
            f"and its assigned_ancestry is {ancestry!r}: a panel's frequencies stand for a "
            "study's of its own ancestry only"
        )
    unnamed = [what for what in (panel["ld_panel_id"], panel["ancestry"])
               if not re.search(rf"(?<!\w){re.escape(what)}(?!\w)", evidence, re.IGNORECASE)]
    if unnamed:
        return (
            f"its frequencies are {panel['ld_panel_id']}'s ({panel['ancestry']}), and its "
            f"{STORED_N_EVIDENCE} does not say so: it must name {' and '.join(unnamed)}"
        )
    return None


def _no_typed_n(typed: int, evidence: str, row: Mapping[str, str]) -> str | None:
    """Why an N typed for an Analysis is not the one N its file holds, as far as the table
    and the release can tell, or None. The table's `stored_n_evidence` must state it as a
    number, as the reviewer read it in the file (GCST90013422 typed 39,410 where its evidence
    says 19,705 would plan 0.747 in place of 1.056: a correction reversed); and it must be no
    more people than the release records for the study, its `sample_size` and, where it
    holds both, its `n_cases` and `n_controls` together: one above is a recorded total to
    correct instead. Below the total, the fault corrected is the N the SD was estimated at;
    equal to it, the N stands and the fault is the frequencies it was estimated over, which
    the evidence must then say (GCST90824165: no n column, its total right, its SD pulled up
    by rare variants' SEs; ADR 0122 decision 26)."""
    stated = {int(found.replace(",", "")) for found in _STATED_NUMBER.findall(evidence)}
    if typed not in stated:
        return (
            f"the table's {TYPED_N} {typed:,} is not a number its {STORED_N_EVIDENCE} "
            f"states ({', '.join(f'{n:,}' for n in sorted(stated)) or 'none'}): a typed N is "
            "the file's one N, as its evidence reads it there"
        )
    return _beyond_the_totals(typed, evidence, row)


def _beyond_the_totals(typed: int, evidence: str, row: Mapping[str, str]) -> str | None:
    """Why a typed N disagrees with the totals the release records for the study, or None:
    more people than one of them, or its `sample_size` with evidence that does not name the
    frequencies the SD was estimated over as the fault."""
    totals = _recorded_totals(row)
    for what, total in totals:
        if not typed <= total:
            return (
                f"the table's {TYPED_N} {typed:,} is more than the {total:,.0f} people the "
                f"release records for the study ({what}): a recorded total that is itself "
                "wrong is corrected there, not by correct_sd"
            )
    if typed == totals[0][1] and not _SAYS_FREQUENCY.search(evidence):
        return (
            f"the table's {TYPED_N} {typed:,} is the study's recorded sample_size, so the N "
            f"the SD was estimated at stands; its {STORED_N_EVIDENCE} must say the fault is "
            "the allele frequencies it was estimated over (rare variants, frequency)"
        )
    return None


def _recorded_totals(row: Mapping[str, str]) -> list[tuple[str, float]]:
    """The totals a release records for a study: its `sample_size`, and its `n_cases` and
    `n_controls` together where it holds both."""
    totals = [("sample_size", _sample_size(row))]
    counts = [_count(row.get(key, "").strip() or "nan") for key in ("n_cases", "n_controls")]
    if all(math.isfinite(count) for count in counts):
        totals.append(("n_cases and n_controls", counts[0] + counts[1]))
    return totals


def _unmeasurable(
    row: Mapping[str, str], n: float | None = None, *, panels_allowed: bool = False
) -> str | None:
    """Why an Analysis's SD cannot be measured from its cells at ``n`` (its `sample_size`
    by default), or None: no usable N, or frequencies that are a reference panel's, from
    which the build would estimate by another tier (`estimated_from_reference_maf`) than
    the source-MAF one this records; a `correct_sd` row's are judged by `_no_panel`
    instead, and an `undo_estimate` row's undo the panel's estimate (``panels_allowed``)."""
    if not panels_allowed and _is_panels(row):
        return (
            f"its {EAF_SOURCE} is {EafSource.REFERENCE_PANEL.value}: its frequencies are a "
            "panel's, and an implied SD is measured from the source's own"
        )
    if math.isnan(_sample_size(row) if n is None else n):
        return (
            f"sample_size {row.get('sample_size', '')!r} gives no N to measure its implied SD by"
        )
    return None


def _sample_size(row: Mapping[str, str]) -> float:
    """An Analysis's `sample_size`, NaN where it is no finite positive number."""
    try:
        n = float(row.get("sample_size", ""))
    except ValueError:
        return math.nan
    return n if math.isfinite(n) and n > 0 else math.nan


def _beyond_the_bound(
    source: Path, arrays: Sequence[SeArray], plans: Sequence[Rescale], n_workers: int = 1
) -> list[str]:
    """Each Analysis a residual plane could decode an SE for above the format's bound once
    rescaled (`store.se_bound`), named with the plane and the bound. A factor below 1 only
    shrinks SEs the release held within it. A floating-point SE, and a residual plane's exact
    exception, are judged where they are multiplied (`rescaled`)."""
    growing = [plan for plan in plans if plan.factor > 1.0]
    faults = []
    for plane, largest in _plane_bounds(source, arrays, n_workers) if growing else ():
        for plan in growing:
            bound = float(largest[plan.analysis_index])
            if not bound * plan.factor * (1.0 + BOUND_SLACK) <= SE_FLOAT16_MAX:
                faults.append(_past_the_bound(plan, plane, bound))
    return faults


def _plane_bounds(
    source: Path, arrays: Sequence[SeArray], n_workers: int
) -> list[tuple[str, np.ndarray]]:
    """Each residual SE plane, by its path in the release, and its bound per Analysis."""
    residual = [array for array in arrays if array.layout is Layout.COEFFICIENTS]
    bounds = largest_decodable([((source / a.group).parent, a.path) for a in residual], n_workers)
    return [(f"{array.group}/{array.sibling('se')}", bound)
            for array, bound in zip(residual, bounds, strict=True)]


def _past_the_bound(plan: Rescale, plane: str, largest: float) -> str:
    return (
        f"{plan.analysis_id!r}: {plan.basis.value}: {plane} could decode an SE of up to "
        f"{largest:.4g}, which its factor {plan.factor:.4g} carries past "
        f"{SE_FLOAT16_MAX:,.0f}, the most a release holds (a bound from its model and "
        "frequencies); leave it out and rebuild it"
    )


def _recorded_lines(source: Path, record: Any) -> list[Mapping[str, Any]]:
    if record is None:
        return []
    faults = record_faults(record)
    if faults:
        raise EffectRescaleRefusal(f"{source}: provenance {RECORD} {'; '.join(faults)}")
    return list(record["analyses"])


def _publish(planned: _Planned, swap: ReleaseSwap, n_workers: int, lock: RunLock) -> RescaleRun:
    """Stage the copy (recorded first, so a run that dies leaves proof it is this command's),
    rescale it, stamp it, hold it to what the command writes, and swap or publish it."""
    run, source = planned.run, Path(planned.run.store)
    lock.staging()
    try:
        copied = release_edit.staged_copy(source, swap.staged, EffectRescaleRefusal)
        before = release_edit.inventory(swap.staged)
        written = _write(run, swap.staged, planned.arrays, n_workers)
        release_id = _stamp(source, swap.staged, run.analyses, planned.lines)
        release_edit.require_only_written(
            swap.staged, before, [*(a.files for a in planned.arrays), *_metadata_files(source)],
            EffectRescaleRefusal,
        )
    except BaseException:
        shutil.rmtree(swap.staged, ignore_errors=True)
        lock.settled()
        raise
    if swap.release == source:
        swap_release(swap)
    else:
        publish_staged(swap)
    lock.settled()
    return replace(
        run, release_id=release_id, arrays=_counted(run.arrays, written),
        bytes_read=sum(w.bytes_read for w in written),
        copy={"seconds": round(copied.seconds, 3), "bytes_consumed": copied.bytes_consumed},
    )


def _counted(
    arrays: Sequence[Mapping[str, Any]], written: Sequence[Written]
) -> list[dict[str, Any]]:
    """Each array's entry with the cells rescaled in it and the units of it read."""
    by_array = [[w for w in written if w.array == number] for number in range(len(arrays))]
    return [{**entry, "cells": sum(w.cells for w in mine), "units": len(mine)}
            for entry, mine in zip(arrays, by_array, strict=True)]


def _metadata_files(release: Path) -> list[str]:
    """Each manifest and `analyses.tsv` of ``release``, a Hybrid's Dense Component's own among
    them, and each Indexed Variant Subset's attributes, which name the release it belongs to."""
    paths = [*manifest_paths(release), *release.rglob("analyses.tsv"),
             *release.glob("**/data.zarr/indexed_subsets/*/zarr.json")]
    return [path.relative_to(release).as_posix() for path in paths]


def _write(
    run: RescaleRun, staged: Path, arrays: Sequence[SeArray], n_workers: int
) -> list[Written]:
    """Every unit rescaled across the workers; a rescaled SE its plane cannot hold refuses."""
    factors = {a.analysis_index: a.factor for a in run.analyses if a.factor != 1.0}
    if not factors:
        return []
    moved = [_move_intercepts(staged, number, a, factors)
             for number, a in enumerate(arrays) if a.layout is Layout.COEFFICIENTS]
    work = _Work(staged, arrays, _held_as(run, arrays, residual=bool(moved)), factors)
    units = list(_units(work))
    unit_bytes = max((_unit_bytes(work, unit) for unit in units), default=0)
    workers = pool_workers(
        n_workers, unit_bytes, what=OPERATION, unit="SE shard", units=len(units), result_bytes=0
    )
    written = [*moved, *ordered_map(_rescale_unit, units, workers, shared=work)]
    _refuse_lost(run, arrays, written)
    return written


def _held_as(run: RescaleRun, arrays: Sequence[SeArray], *, residual: bool) -> np.dtype:
    """The type every copy of an SE is rounded in: `float32` beside a residual plane, whose
    SEs decode so; a `float16` plane's own type beside one."""
    floats = [a for a in arrays if a.layout is not Layout.COEFFICIENTS]
    if not residual:
        return np.dtype(f"f{min(a.itemsize for a in floats)}")
    if any(a.itemsize != 4 for a in floats):
        raise EffectRescaleRefusal(
            f"{run.store} holds a residual SE plane beside a float16 one, which no build writes"
        )
    return np.dtype(np.float32)


#: How near a moved intercept's effective factor, ``exp(c0' - c0)`` with ``c0'`` held as
#: `float32`, must be to the factor: within half a `float32` step of an intercept below 16 in
#: magnitude (an SE above 1e-7). The rule that holds a Top-Hit copy to its plane allows
#: 1e-6 (`top_hits.se`), and the copy itself is rounded once more, by 6e-8.
INTERCEPT_RTOL = 5e-7


def _move_intercepts(
    staged: Path, number: int, array: SeArray, factors: Mapping[int, float]
) -> Written:
    """A residual plane's coefficients with each rescaled Analysis's intercept moved by
    ``log(factor)``, written whole and read back. One where `float32` cannot carry the
    factor within `INTERCEPT_RTOL` is lost, and refuses the run (`_refuse_lost`)."""
    group = open_group_for_write(staged / array.group, mode="a")
    coefficients = group[array.path]
    held = np.asarray(coefficients[:])
    moved = held.copy()
    lost: dict[int, int] = {}
    for index, factor in factors.items():
        intercept = np.float32(float(held[index, 0]) + math.log(factor))
        achieved = math.exp(float(intercept) - float(held[index, 0]))
        if not (np.isfinite(intercept) and abs(achieved / factor - 1.0) <= INTERCEPT_RTOL):
            lost[index] = 1
        moved[index, 0] = intercept
    if not lost:
        require_whole_shard_write(coefficients, (slice(None), slice(None)))
        coefficients[:] = moved
        if not np.array_equal(np.asarray(coefficients[:]), moved):
            raise EffectRescaleRefusal(f"{array.group}/{array.path}: read back otherwise")
    return Written(number, 0 if lost else len(factors), held.nbytes, lost)


def _refuse_lost(
    run: RescaleRun, arrays: Sequence[SeArray], written: Sequence[Written]
) -> None:
    """Refuse the run, naming every Analysis with an SE its true scale puts beyond what the
    release can hold: a build leaves such an association out and counts it (spec §15, ADR
    0068), which only a rebuild of the Analysis does."""
    lost: dict[int, dict[str, int]] = {}
    for done in written:
        for index, count in done.lost.items():
            by_array = lost.setdefault(index, {})
            name = f"{arrays[done.array].group}/{arrays[done.array].path}"
            by_array[name] = by_array.get(name, 0) + count
    if not lost:
        return
    names = {plan.analysis_index: plan.analysis_id for plan in run.analyses}
    said = "; ".join(
        f"{names[index]} ({', '.join(f'{n} in {name}' for name, n in sorted(found.items()))})"
        for index, found in sorted(lost.items())
    )
    raise EffectRescaleRefusal(
        f"{len(lost)} Analysis(es) have rescaled SEs that are not values the release can hold: "
        f"{said}; leave them out of the table and rebuild them. Nothing was swapped"
    )


def _unit_bytes(work: _Work, unit: Unit) -> int:
    """What rescaling a unit holds: its SEs twice (as written and read back) and, for the
    elements rescaled, their double-precision products; a 1-D unit's Analyses beside them."""
    array = work.arrays[unit[0]]
    cells = math.prod(hi - lo for lo, hi in unit[1])
    if array.layout in (Layout.GRID, Layout.ROWS):
        lo, hi = unit[1][1 if array.layout is Layout.GRID else 0]
        share = sum(lo <= index < hi for index in work.factors) / max(hi - lo, 1)
        return int(cells * (2 * array.itemsize + 32 * share))
    return cells * (2 * array.itemsize + 32)


def _write_rows(staged: Path, plans: Sequence[Rescale]) -> None:
    """Each `analyses.tsv` of the staged copy given each planned Analysis's columns: the scale
    columns, and an N column where a plan sets it and the table holds it
    (`completion_reference_n` only in a completed release's, which every table carries), and
    the effect labels where a plan sets one, blank for every Analysis that has none."""
    by_id = {plan.analysis_id: plan.after for plan in plans}
    resized, labels = _planned_of(plans, N_COLUMNS), _planned_of(plans, EFFECT_LABEL_COLUMNS)
    for table in sorted(staged.rglob("analyses.tsv")):
        rows = read_analyses(table).rows
        held = [column for column in resized if column in rows[0]]
        write_analysis_columns(table, _columns(rows, by_id, (*SCALE_COLUMNS, *held, *labels)))


def _planned_of(plans: Sequence[Rescale], columns: Sequence[str]) -> list[str]:
    """Those of ``columns`` that some plan sets."""
    return [column for column in columns if any(column in plan.after for plan in plans)]


def _columns(
    rows: Sequence[Mapping[str, str]], by_id: Mapping[str, Mapping[str, str]],
    columns: Sequence[str],
) -> dict[str, list[str]]:
    """Each of ``columns`` down a table's rows: a planned Analysis's value, else the row's."""
    return {column: [by_id.get(row["analysis_id"], row).get(column, row.get(column, ""))
                     for row in rows] for column in columns}


def _stamp(
    source: Path, staged: Path, plans: Sequence[Rescale], lines: Sequence[Mapping[str, Any]]
) -> str:
    """The staged copy's metadata: each Analysis's scale columns, the record, a lineage entry
    on every manifest, and a fresh `release_id`."""
    from opengwasdb.overview import refresh_overview_html
    from opengwasdb.store.fingerprint import release_fingerprint

    _write_rows(staged, plans)
    rows = read_analyses(staged / "analyses.tsv").rows
    now = datetime.now(UTC)
    store_id = json.loads((source / "manifest.json").read_text(encoding="utf-8"))["store_id"]
    release_id = f"{store_id}-s-{now:%Y%m%dT%H%M%SZ}"
    entry: dict[str, Any] = {
        "source_release_id": open_store(source).manifest.release_id,
        "source_fingerprint": release_fingerprint(source),
        "increment_release_id": None,
        "added": [],
        "dropped": [],
        "n_analyses_before": len(rows),
        "n_analyses_after": len(rows),
        "source_record": None,
        "reason": _lineage_reason(plans),
        "tool": COMMAND,
        "opengwasdb_version": __version__,
        "opengwasdb_git_hash": installed_commit(),
        "at": now.isoformat(),
    }
    record = {"command": COMMAND,
              "analyses": [*lines, *(plan.record(now.isoformat()) for plan in plans)]}

    def edit(path: Path, data: dict[str, Any]) -> None:
        provenance = data.setdefault("provenance", {})
        provenance["lineage"] = [*provenance.get("lineage", []), entry]
        if path.parent == staged:
            provenance[RECORD] = record

    stamp_manifests(staged, release_id, now.isoformat(), edit)
    for holder in _subset_holders(staged):
        # No Variant Index moves, so a subset is still this release's cells: it is renamed to
        # it, as a rewrite's are (ADR 0061), or the Store Reader would call it stale.
        version = json.loads((holder / "manifest.json").read_text(encoding="utf-8"))
        restamp_indexed_subsets(
            holder, release_id=release_id, format_version=str(version["format_version"])
        )
    refresh_overview_html(staged, read_analyses(staged / "analyses.tsv"))
    return release_id


def _lineage_reason(plans: Sequence[Rescale]) -> str:
    labelled = sum(plan.basis is Basis.LABELS_ONLY for plan in plans)
    said = ((len(plans) - labelled, "effect scale corrected"), (labelled, "effect labels set"))
    return "; ".join(f"{what} for {n} Analyses" for n, what in said if n)


def _subset_holders(release: Path) -> list[Path]:
    """The release's or its Dense Component's directory, where it holds a subset."""
    return [path.parent for path in manifest_paths(release)
            if (path.parent / "data.zarr" / "indexed_subsets").is_dir()]


def record_faults(record: Any) -> list[str]:
    """What a stored `provenance.effect_rescale` holds that this command does not write.
    Which Analyses its lines name is the reader's to check."""
    if not isinstance(record, Mapping) or set(record) != RECORD_KEYS:
        return [f"is {record!r:.120}, not a record holding exactly {sorted(RECORD_KEYS)}"]
    faults = [] if record["command"] == COMMAND else [f"command is {record['command']!r:.80}"]
    if not isinstance(record["analyses"], list):
        return [*faults, f"analyses is {record['analyses']!r:.80}, not a list"]
    for i, line in enumerate(record["analyses"]):
        if not _is_line(line):
            faults.append(f"analyses[{i}] is {line!r:.160}, not a line {COMMAND} writes")
    return faults or _chain_faults(record["analyses"])


def _chain_faults(lines: Sequence[Mapping[str, Any]]) -> list[str]:
    """Where an Analysis's lines do not chain: each later line must start from what the one
    before it wrote, and a line of a basis that moves cells, after a line that moved them,
    must follow (`FOLLOWS`) the `at` of the line before it, as the command allows a second
    factor only so; the first line, a line no factor of the Analysis's preceded, and a line
    of a basis that moves no cell (`_MOVES_NO_CELL`) follow none."""
    return [fault for aid, mine in _history(lines).items() for fault in _one_chain(aid, mine)]


def _starts_from(line: Mapping[str, Any], before: Mapping[str, Any]) -> bool:
    """Whether a line's `from` is what the line before it wrote, on the columns both hold."""
    return all(line["from"][key] == before["to"][key]
               for key in line["from"] if key in before["to"])


def _one_chain(aid: str, mine: Sequence[Mapping[str, Any]]) -> Iterator[str]:
    """Where one Analysis's lines, in order, do not chain (`_chain_faults`)."""
    rescaled = False
    for i, line in enumerate(mine):
        before = mine[i - 1] if i else {"to": {}, "at": None}
        wanted = before["at"] if rescaled and line["basis"] not in _MOVES_NO_CELL else None
        if not _starts_from(line, before):
            yield (f"{aid!r}: a line at {line['at']} does not start from what the line before "
                   "it wrote")
        if line.get(FOLLOWS) != wanted:
            yield f"{aid!r}: a line at {line['at']} follows {line.get(FOLLOWS)!r}, not {wanted!r}"
        rescaled = rescaled or line["factor"] != 1.0


#: The keys a line holds beyond `LINE_KEYS`, by its basis: a `linear_0_1` line whose guard read
#: the cells adds `implied_sd`, a `divide_sd` line adds it and the `source_unit` stated, and a
#: `correct_sd` line adds it (with the stored N it used), the same cells measured at the
#: recorded `sample_size` and the `stored_n_evidence` stated, the `n` typed where it was,
#: and, where its frequencies are a panel's, the panel and `implied_sd` by frequency band.
_EXTRA_KEYS: Mapping[str, frozenset[frozenset[str]]] = {
    Basis.LINEAR_0_1.value: frozenset({frozenset(), frozenset({IMPLIED_KEY})}),
    Basis.DIVIDE_SD.value: frozenset({frozenset({IMPLIED_KEY, SOURCE_UNIT})}),
    Basis.CORRECT_SD.value: frozenset(
        frozenset({IMPLIED_KEY, IMPLIED_AT_KEY, IMPLIED_ALL_KEY, STORED_N_EVIDENCE}) | typed | panel
        for typed in (frozenset(), frozenset({TYPED_N}))
        for panel in (frozenset(), frozenset({PANEL_KEY, BANDS_KEY}))),
    Basis.UNDO_ESTIMATE.value: frozenset(
        frozenset({IMPLIED_KEY, said}) | beyond
        for said in (SOURCE_UNIT, NUMERIC_ARGUMENT)
        for beyond in (frozenset(), frozenset({BEYOND_TOLERANCE}))),
    Basis.SAMPLE_SIZE_ONLY.value: frozenset({frozenset()}),
    Basis.KNOWN_SD.value: frozenset({frozenset({TRAIT_SD, TRAIT_SD_EVIDENCE})}),
}
#: The keys any line may hold beside its basis's: the evidence for the N it records, and the
#: line it follows (`_chain_faults` judges which).
_ANY_LINE_KEYS = frozenset({SAMPLE_SIZE_EVIDENCE, FOLLOWS})


def _is_line(line: Any) -> bool:
    """One of the four shapes the command writes: a bare line; a `linear_0_1` line whose
    guard read the cells, with `implied_sd`; a `divide_sd` line, with `implied_sd` and the
    `source_unit` the table stated; a `correct_sd` line, whose `implied_sd` alone carries the
    stored N it used, with `implied_sd_at_sample_size` and the `stored_n_evidence` stated,
    the `n` typed where it was measured by one, and, where its frequencies are a panel's,
    the panel and `implied_sd` by frequency band, each band within the limit recorded."""
    if not isinstance(line, Mapping):
        return False
    extra = frozenset(line) - LINE_KEYS
    if not _is_bare_line({key: value for key, value in line.items() if key not in extra}):
        return False
    return _is_shaped(line, extra) and _measurements_agree(line) and _basis_agrees(line)


def _is_shaped(line: Mapping[str, Any], extra: frozenset[str]) -> bool:
    """A line's keys beyond `LINE_KEYS` are its basis's, each holding what it must, and it
    carries its N's evidence exactly where its sides hold the N."""
    holds = _holds(line["basis"])
    shaped = extra - _ANY_LINE_KEYS in _EXTRA_KEYS.get(line["basis"], frozenset({frozenset()}))
    return (shaped and all(holds[key](line[key]) for key in extra)
            and (SAMPLE_SIZE_EVIDENCE in line) == (SAMPLE_SIZE in line["to"]))


def _basis_agrees(line: Mapping[str, Any]) -> bool:
    """What a line's basis says of its factor and columns: an `undo_estimate` line multiplies
    by the SD a build estimated, as it recorded it, and labels the Analysis declared
    standardised; a `sample_size_only` or `labels_only` line moves no cell and no scale
    column; and any line's labels agree (`line_labels_agree`)."""
    agrees = _BASIS_AGREES.get(line["basis"])
    return (agrees is None or agrees(line)) and line_labels_agree(
        line, only=line["basis"] == Basis.LABELS_ONLY.value,
        never=line["basis"] == Basis.SAMPLE_SIZE_ONLY.value)


def _undo_agrees(line: Mapping[str, Any]) -> bool:
    """An `undo_estimate` line's factor is the estimated SD its `from` records, and its `to`
    what a build of a source per SD writes."""
    was, now = line["from"], line["to"]
    try:
        divided_by = float(was["original_sd"])
    except ValueError:
        return False
    return (line["factor"] == divided_by and was["original_sd_method"] in _ESTIMATED
            and now["stored_effect_scale"] == StoredEffectScale.SD.value
            and now["original_sd_method"] == OriginalSdMethod.DECLARED_STANDARDISED.value
            and now["original_sd"] == "")


def _keeps_scale_agrees(line: Mapping[str, Any]) -> bool:
    """A `sample_size_only` or `labels_only` line moves no cell and no scale column but
    the N's kind."""
    was, now = line["from"], line["to"]
    return line["factor"] == 1.0 and all(
        now[key] == was[key] for key in SCALE_COLUMNS if key != "sample_size_kind")


_BASIS_AGREES: Mapping[str, Callable[[Mapping[str, Any]], bool]] = {
    Basis.UNDO_ESTIMATE.value: _undo_agrees,
    Basis.SAMPLE_SIZE_ONLY.value: _keeps_scale_agrees,
    Basis.LABELS_ONLY.value: _keeps_scale_agrees,
    Basis.KNOWN_SD.value: known_sd_line_agrees,
}


def _holds(basis: str) -> Mapping[str, Callable[[Any], bool]]:
    """What each extra key of a line of ``basis`` must hold: a `correct_sd` or
    `undo_estimate` line's `implied_sd` carries the N it was measured by."""
    if basis in (Basis.CORRECT_SD.value, Basis.UNDO_ESTIMATE.value):
        return {**_EXTRA_HOLDS, IMPLIED_KEY: _is_implied_at_own_n}
    return _EXTRA_HOLDS


def _measurements_agree(line: Mapping[str, Any]) -> bool:
    """A `correct_sd` line's measurements of one sample: its cells of every frequency at
    least those above the floor, and, where it types an N, both measured by it alone, least
    to most. Any other line holds what its shape allows."""
    if IMPLIED_ALL_KEY not in line:
        return True
    every = line[IMPLIED_ALL_KEY]
    if every["cells"] < line[IMPLIED_KEY]["cells"]:
        return False
    if BANDS_KEY in line and not _flat(line[BANDS_KEY], line[IMPLIED_KEY]):
        return False
    if TYPED_N not in line:
        return True
    typed = int(line[TYPED_N])
    alone = {"min": typed, "median": float(typed), "max": typed}
    return bool(line[IMPLIED_KEY]["n"] == alone and every["n"] == alone)


def _is_unit(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def _is_bare_line(line: Any) -> bool:
    return isinstance(line, Mapping) and set(line) == LINE_KEYS and all((
        line["basis"] in _BASES,
        type(line["factor"]) is float and 0 < line["factor"] < math.inf,
        _is_sides(line["from"], line["to"]),
        *(isinstance(line[key], str) and bool(line[key]) for key in _LINE_TEXT),
    ))


def _is_sides(was: Any, now: Any) -> bool:
    """A line's `from` and `to`: mappings of the same columns, one of `_SIDE_KEYS` and any
    effect labels (`line_labels_agree` judges which)."""
    return (isinstance(was, Mapping) and isinstance(now, Mapping) and set(was) == set(now)
            and set(was) - sides_labels(was) in _SIDE_KEYS)


def _is_implied(value: Any) -> bool:
    return isinstance(value, Mapping) and set(value) == IMPLIED_KEYS and all((
        type(value["sd"]) is float and 0 < value["sd"] < math.inf,
        type(value["dispersion"]) is float and 0 <= value["dispersion"] < math.inf,
        type(value["cells"]) is int and value["cells"] >= MIN_IMPLIED_CELLS,
    ))


def _is_implied_at_own_n(value: Any) -> bool:
    """A `correct_sd` line's `implied_sd`: one measured at each cell's own stored N, with
    the least, median and most of them, over cells above a minor allele frequency
    (`maf_min`, of 0.5 at most)."""
    if not isinstance(value, Mapping) or set(value) != IMPLIED_KEYS | {"n", "maf_min"}:
        return False
    floor = value["maf_min"]
    return _is_implied_with_n({key: value[key] for key in IMPLIED_KEYS | {"n"}}) and (
        type(floor) is float and 0 < floor <= 0.5)


def _is_implied_with_n(value: Any) -> bool:
    """An implied SD measured at each cell's own N, with the least, median and most."""
    if not isinstance(value, Mapping) or set(value) != IMPLIED_KEYS | {"n"}:
        return False
    return _is_implied({key: value[key] for key in IMPLIED_KEYS}) and _is_stored_n(value["n"])


def _is_stored_n(n: Any) -> bool:
    """The stored N an implied SD used: whole least and most, a median between them."""
    if not isinstance(n, Mapping) or set(n) != STORED_N_KEYS:
        return False
    least, median, most = n["min"], n["median"], n["max"]
    return (type(least) is int and type(most) is int and type(median) is float
            and 1 <= least <= median <= most)


def _is_panel(value: Any) -> bool:
    """A panel a line names: its id and ancestry, each a string."""
    return isinstance(value, Mapping) and set(value) == PANEL_KEYS and all(
        _is_unit(value[key]) for key in PANEL_KEYS)


def _is_bands(value: Any) -> bool:
    """`implied_sd` by frequency band: one measurement at each cell's own N in each of the
    `FREQUENCY_BANDS`, in order, and the limit (`within`) they were held to."""
    if not isinstance(value, Mapping) or set(value) != {"bands", "within"}:
        return False
    bands, within = value["bands"], value["within"]
    return (type(within) is float and 0 < within < 1 and isinstance(bands, list)
            and len(bands) == len(FREQUENCY_BANDS)
            and all(_is_band(band, edges) for band, edges in zip(bands, FREQUENCY_BANDS,
                                                                  strict=True)))


def _is_band(band: Any, edges: tuple[float, float]) -> bool:
    """One frequency band's measurement, at each cell's own N, between ``edges``."""
    return (isinstance(band, Mapping) and set(band) == BAND_KEYS
            and (band["maf_min"], band["maf_max"]) == edges
            and _is_implied_with_n({key: band[key] for key in IMPLIED_KEYS | {"n"}}))


def _flat(bands: Mapping[str, Any], implied: Mapping[str, Any]) -> bool:
    """Each band's SD within the recorded limit of `implied_sd`'s, and the bands holding
    exactly the cells it is a median of: they divide the frequencies above its floor."""
    within, sd = bands["within"], implied["sd"]
    return (sum(band["cells"] for band in bands["bands"]) == implied["cells"] and all(
        abs(band["sd"] / sd - 1.0) <= within for band in bands["bands"]))


#: The columns a line's `from` and `to` hold, the same on both: the scale columns, and the N
#: columns where its row recorded a sample size (`completion_reference_n` in a completed
#: release's).
_SIDE_KEYS = (set(SCALE_COLUMNS), {*SCALE_COLUMNS, SAMPLE_SIZE}, {*SCALE_COLUMNS, *N_COLUMNS})


def _is_at(value: Any) -> bool:
    """An `at` a line follows: a time as the command writes one."""
    if not isinstance(value, str):
        return False
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


_EXTRA_HOLDS: Mapping[str, Callable[[Any], bool]] = {
    IMPLIED_KEY: _is_implied,
    IMPLIED_AT_KEY: _is_implied,
    IMPLIED_ALL_KEY: _is_implied_with_n,
    SOURCE_UNIT: _is_unit,
    STORED_N_EVIDENCE: _is_unit,
    TYPED_N: lambda value: isinstance(value, str) and bool(_WHOLE.fullmatch(value)),
    PANEL_KEY: _is_panel,
    BANDS_KEY: _is_bands,
    NUMERIC_ARGUMENT: lambda value: _is_unit(value) and bool(re.search(r"\d", value)),
    BEYOND_TOLERANCE: _is_unit,
    SAMPLE_SIZE_EVIDENCE: _is_unit,
    FOLLOWS: _is_at,
    TRAIT_SD: _is_unit,
    TRAIT_SD_EVIDENCE: _is_unit,
}


__all__ = [
    "COMMAND",
    "OPERATION",
    "RECORD",
    "TABLE_COLUMNS",
    "Basis",
    "EffectRescaleRefusal",
    "Rescale",
    "RescaleRun",
    "record_faults",
    "rescale_effects",
    "rescaled",
    "se_arrays",
]
