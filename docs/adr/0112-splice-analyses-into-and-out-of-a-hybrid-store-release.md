# Splice: Analyses enter and leave a published Hybrid Store Release by building small and splicing

## Status

**Extended by [ADR 0125](0125-splice-takes-a-dense-store-release-on-a-fixed-axis.md)**: splice
also takes a Dense release, on a Variant Axis that never changes. What this ADR decides for a
Hybrid stands.

Proposed. Issue [#520](https://github.com/opengwas/opengwasdb/issues/520), the design ticket of
epic [#508](https://github.com/opengwas/opengwasdb/issues/508). The implementing tickets are
[#521](https://github.com/opengwas/opengwasdb/issues/521) (drop) and
[#522](https://github.com/opengwas/opengwasdb/issues/522) (add). The registry half,
[opengwas/opengwasdb-stores#546](https://github.com/opengwas/opengwasdb-stores/issues/546),
follows this ADR and amends stores ADR 0004.

Where each decision comes from:

- **The owner's rulings of 28 Nov 2026** (the last comment on #508), marked *(owner)*:
  1. build against format 0.3.0 now;
  2. keep the Store id and write a new Store Release with a lineage list;
  3. drop physically and renumber, with no tombstones;
  4. add by building small, then splicing, with removal as the same operation's other direction.
- **The owner's rulings on this ADR's review** (Gibran Hemani, 28 Nov 2026, in the
  orchestration of #508), marked *(owner, review)*:
  - **D1 = A.** An added Analysis's EAF orientation is verified against the release's stored
    EAF Baselines (§3).
  - **D2 = A.** `eaf` within the residual-step bound counts as equivalent to a union build,
    and kept Analyses' answers never change (§5).
  - **Removal on real data** is proven by a staged, never-published drop from OGS-00011
    (§8c). OGS-00011's first increment is add-only.
- **The owner's rulings of 29 Nov 2026** (rulings 7–9 of the orchestration of #508), marked
  *(owner, 29 Nov)*:
  - **No splice of OGS-00011 0.3.0.** It carries debt today's rules call errors (#410's
    assembly gaps, no #510 evidence, about 3.19M code-15 SNVs), so any splice of it fails
    `validate` on main. GCST90132314 joins OGS-00011 through its 0.4.0 rebuild. Splice gains
    no rule for carrying old debt, and `validate` is not relaxed for a release with lineage.
    This supersedes ruling 6's target and the 0.3.0 part of ruling 1.
  - **The add is proven on a clean release**: the Trial Store fixtures, and a small real
    Hybrid built under today's rules (§8a run on real sources).
  - **§3 pins the build rules** (the Admission rule set and the build's own rule versions,
    #410, #510, #257, #325): an Increment built under other rules than SOURCE's is refused.
  - **ogquery 0.8.0's `eaf_logit_tolerance`** is D2's comparison (§5, §13).
- **The owner's ruling 10** (29 Nov 2026), marked *(owner: ruling 10)*: an add into a
  release whose `se` is `int8_residual` is coded rather than refused. Each added Analysis is
  fitted its own `se_coefficients` and must pass the SE gates under the release's frozen
  range, or the add is refused by name; kept Analyses are untouched, and a `float16`
  release is unchanged (§3, §4, §5, §8a). *Amended by the owner, 31 December 2026*
  (Gibran Hemani, `explodecomputer`, answering "Yes" to the question put with the
  measurements below; opengwas/opengwasdb-stores#647): **the 2% exception budget counts
  observed SEs alone.** The 1% error budget still covers every cell. A release an earlier
  engine wrote with `--defer-proof` is held to this rule when `--prove-only` runs, so one
  with an added Analysis over it is refused until that Analysis is mended or left out.
  OGS-00009's first Increment showed why. The splice refused 129 of its 1,126 Analyses, for
  155,966,290 exceptions. An offline count over the same cells, coded against the
  Increment's own EAF, put 99.9% of them in imputed cells the panel predicts poorly (99% of
  the Increment's imputed exceptions have a stored `r2_pred` code of 87 or less, of 255),
  whose SEs are rightly large, and found no Analysis over 0.016% among its observed SEs. A build has no
  imputed cell and a completion records them and never refuses (#301), so the release
  itself held 456 of its 2,514 Analyses over the same limit, up to 12.1%. An exception is
  held exactly: the budget is about space, here at most 1.9 GB before compression on a
  67 GB release.
- **The owner's ruling of 30 Nov 2026** in the #508 orchestration, “Ship 0.3.1 in #508.”
  A Hybrid root with the manifest-declared collision record takes format 0.3.1. A root
  without that record and the nested Dense Component retain 0.3.0 (§9, §11).
- **The orchestrator's rulings in the orchestration of #508** (28 Nov 2026), marked
  *(ruling)*:
  - **F1:** `provenance.lineage` leaves the format stamp to the release's features (§9).
  - **Review round 2:**
    - the ancestry-filter refusal (§3);
    - source pins by build-time digest or attestation (§3);
    - the proof's probes (§8b);
    - Rho (§4, §8);
    - crossover baselines (§4);
    - orphan variants (§6);
    - D1's gates (§3);
    - the rsID asymmetry (§7).
- **This ADR**, marked *(this ADR)*.
- **Amended 14 December 2026** (#579, epic per-variant N; the owner's rulings of 12 and 14
  Dec 2026), for the targeted repair that replaces OGS-00011's 435 affected Analyses by one
  Increment instead of completing all 3,317 again. Four changes, each with its fixture:
  1. *(§4, `analyses.tsv`)* An Increment completed under ADR 0116's amended decision 2
     records `completion_reference_n`; a 0.4.0 SOURCE completed before it does not. The
     splice no longer refuses that Increment: it writes the column for SOURCE's kept rows
     from what SOURCE's completion applied, each kept completed row's `sample_size` and
     blank otherwise (`splice_reference_n`), and the lineage entry records it
     (`completion_reference_n`: `filled_from`, `analyses`, `why`). The answer proof holds
     each filled value to the one SOURCE's row implies and permits nothing else. The
     reverse, a SOURCE recording the column and an Increment that does not, which would
     have left the added rows blank, is refused by name. *Superseded in part, 17 December
     2026 (ADR 0116's clarification of that date, #597):* the column's absence alone does
     not show which rule SOURCE's completion applied (#579). For a kept `analysis_level`
     Analysis the fill is the reference N under either rule; for a kept Analysis that keeps
     per-variant N it is a recorded fill, not evidence of the rule, pending positive
     evidence validated independently (#596), which opengwasdb does not check yet.
  2. *(§4, provenance)* `completion.not_imputed`, the Analyses a completion left
     Observed-Only by name (spec §12), is a sparse per-Analysis record like
     `sample_size.analyses`: each side's entries are carried. So is
     `sample_size_repair.analyses` (16 Dec), the line per Analysis `repair-sample-sizes`
     writes into a release it repaired in place (OGS-00011's of 13 Dec): the kept
     Analyses' lines are carried, and an added Analysis, built with its N, holds none.
     `--plan` now refuses any per-Analysis provenance list splice does not know, before
     anything is staged; OGS-00011's first splice met it only at the tables phase.
     *Clarified 17 Dec (#597, the owner's decisions of that day).* One schema check
     (`splice_add.refuse_unsupported_provenance`), one traversal of every mapping and list,
     holds both manifests of SOURCE (a drop's too) and of the Increment, in `--plan` and
     again as the writer carries them. Lengths are read against each input's own
     Analyses, never inferred from a list's length. Each record is held to its writer:
     `se_out_of_range` by `LeftOut.from_provenance` (`observed` and `imputed`), and
     `crossover_overwritten` on the Dense Component only, with its format's counts
     (`completion.schema.crossover_parts`: `n_below_floor` from 0.4.0), each a non-negative
     integer per Analysis; a missing, additional or null part, or a block on the way that
     is not a mapping, is refused even where both inputs agree, and only an absent key
     means absent. A known keyed list is a list of records, each naming by a text
     `analysis_id` a distinct Analysis of its own input; held as anything else it is
     refused, never rebuilt. An unknown keyed list is refused in an add, and in a drop
     where a list holds it, so no filter reaches it. An `analysis_index` is refused
     wherever it is, lineage and every record included. Numbers by position under
     `completion`, through lists of mappings too, are refused outside the indexed
     records; any other list, of any length, is ordinary metadata and is kept whole, and
     the lineage's own records are history. `sample_size_repair` is held to its writer
     (`store.sample_size_repair.record_faults`): the root manifest only, its keys,
     command, engine version and inputs, each line read back as an `AnalysisRepair`
     (an outcome's own counters only, `cells_unreached` always 0), text `flagged` ids
     that are the lines whose outcome is `flagged`. Its lines and `flagged` are both
     filtered to the kept, payloads unchanged; a replaced Analysis keeps no repair
     evidence, and an Increment's repair record is refused, since it was built with its N.
     *Clarified 18 Dec (#597).* The plan makes the provenance join, not only its check
     (`splice.PlannedProvenance`): each manifest's per-Analysis lists are resolved against
     the kept, dropped and added ids by the rules the writing meets (the sparse lists, a
     list one side lacks rebuilt where its absence says what each record is, refused
     where it does not), so an Increment without SOURCE's `eaf_orientation.analyses` is
     refused by `--plan` and before staging. The writer writes that planned join, once
     each input's manifest still holds what it was planned from, and refuses it
     otherwise; it never joins a second time. The planned root evidence must also hold
     a record for each kept and added Analysis that owes one, by the predicate
     `validate` uses (`model.analyses.owes_orientation_record`: `eaf_scope=association`
     with a recorded outcome), so one missing row is refused before staging too, and
     not only after the surgery, or never under `--defer-proof`. A repair line's
     `rows_matched` and `rows_unmatched` are both routed rows, as the repair's join
     counts them, so their sum never exceeds `rows_routed` (`AnalysisRepair`).
  3. *(§4, provenance)* A completion writes `completion.crossover_overwritten` only where its
     fold overwrote a cell, so a side without it is read as zeros for its Analyses under the
     other side's keys, where before the add was refused. Only an absent key means that: a
     record held as null, or one that is not a non-negative integer count per Analysis, is
     a lost or damaged record and is refused (fix round 1). Any other indexed record one
     side lacks is still refused.
  4. *(§1, §8)* `--defer-proof` writes the release without the proof and `validate`, which
     dominate a splice's time (§10: 248 of the rehearsal's 445 minutes, and 36 more): the
     report gives both as `deferred`, the lineage entry records `proof: deferred`, and
     `--prove-only`, unchanged, proves the release later. This applies the owner's ruling of
     12 Dec that a targeted repair gets no full validation. The default is unchanged.

**The rule for every equivalence gap.** Wherever a splice could differ from a union build,
this ADR does one of three things, and says which:

- splice matches the union;
- the difference is named as permitted, with a fixture case in #522's equivalence test;
- splice refuses.

It claims equality only where the code gives it.

What this ADR changes in other documents:

- Spec §2b (new): `provenance.lineage`, the record a spliced release carries of the releases
  it derives from.
- **Spec §21.1 is amended** (and §21.0 reconciled with it): a `provenance` block that only
  records how a release was made is a compatible change that does not move
  `format_version`. `converted_from` and `lineage` are its two instances (§9). This narrows
  [ADR 0038](0038-store-format-versioning-and-migration-policy.md) §1's "a new `provenance`
  block", and ADR 0038 carries a note saying so.
- CONTEXT.md: two new terms, **Splice** and **Increment**.
- [ADR 0066](0066-withhold-an-rsid-its-sources-dispute.md): §7 supersedes, for a splice
  only, its rule that two allele orders which each agree internally keep the first name.
  ADR 0066 carries a note stating §7's rule exactly.
- [ADR 0002](0002-store-local-variant-indices.md) is extended, not contradicted. It already
  says Variant Indices are per release. §2 says the same of `analysis_index`, which no ADR
  stated before.

## Context

A published Store Release's membership is fixed. The only way to add or remove an Analysis
is to rebuild the Store. OGS-00011 (3,245 Analyses, Hybrid, Reference-Completed, 0.3.0) took
**71,851 s to build and 74,651 s to complete**, 40.7 h together, measured
(`/data/opengwasdb/stores/OGS-00011/records/{build,complete}.json`, `elapsed_seconds`). Every
recorded step of that release sums to **168,666 s, 46.9 h** (measured, the same records,
excluding the 0.2.3 → 0.3.0 `rewrite-release` and the zero-length `register` records).

Its first increment adds 89 Analyses (ruling 6, stores#557). stores#557 also named one member
whose scale flips from quantitative to case-control, GCST008970, but it was never an OGS-00011
member, so the first increment drops nothing *(owner, review)*. Removal is needed for defects:
on 26 Nov 2026, 11 Analyses with mis-scaled z were found in the published Hybrids OGS-00032
and OGS-00033 (stores#520, #532).

What the code holds, which this design rests on:

- **The Dense axis comes from the build's inputs, not the data.** A Variant Reference build
  stores every reference ALID as a Dense row, observed or not, narrowed by
  `--reference-panel` when one is given and consistent (`layouts/hybrid/build.py:744`
  `_resolve_reference_panel`). Completion then appends every LD panel variant the source
  lacks (`layouts/dense/complete.py:522` `_union_variant_table`). OGS-00011 grew from
  13,718,605 to 14,564,257 rows this way, 845,652 new panel variants (measured, `complete.json`
  stdout). It was built with no `--reference-panel` (`build.json` argv). Two releases built
  from one Variant Reference and one reference-panel selection, and completed against one LD
  panel, have the same Dense axis row for row, with the same split between reference rows and
  panel-added rows.
- **Reference Completion is per Analysis, but whether it imputes depends on the membership.**
  It imputes one Analysis at a time within each LD block, from that Analysis's own observed z
  and SE and the panel's LD and EAF (`completion/block.py:105` `complete_block_for_analysis`,
  the loop at `:268`). No Analysis's imputed cells depend on another's. **Which Analyses it
  imputes depends on the final membership:** when no row carries `assigned_ancestry`, every
  Analysis is imputed (`completion/ancestry_filter.py:82` `derive_impute_analysis_ids`).
- **The shared axis holds every resolved key, not only every observed one.** The shared axis
  is `sorted_alids(panel ∪ off_panel)` (`layouts/hybrid/build.py:770` `_partition_variants`;
  `variants/axis.py:61`). Keys are routed and partitioned before admission (`build.py:926`),
  and `_build_shared_key_table` (`build.py:1613`) puts every resolved off-reference key on the
  axis before the fold (`build.py:1496`), which can discard all of a key's associations. So a
  union build's axis can hold off-panel variants with no association. A new off-panel variant
  interleaves into the axis and renumbers every row after it, and `_build_shared_key_table`
  returns that `old_to_new` map.
- **A key's assembly is decided over the whole build.** A source key declared under both
  assemblies has no single locus and is dropped with its associations
  (`layouts/hybrid/key_table.py:448` `resolve_keys`). Each Analysis's effective assembly is
  its manifest row's `source_assembly`, or the CLI default when the row omits it
  (`layouts/build_manifest.py:350–383`; `cli/main.py:146`). OGS-00011's work manifest has no
  `source_assembly` column, so all 3,245 rows took `--source-assembly hg38` (measured,
  `work/analyses.tsv` and `build.json` argv).
- **Panel crossovers are folded per association, against the Dense baseline.** A completed
  Hybrid moves each Overflow association whose variant the LD panel added onto the Dense
  Component, as an observed cell (`layouts/hybrid/complete.py:803` `_fold_panel_crossovers`),
  coded against the Dense baseline (`:844`). Completion leaves that baseline NaN on every
  panel-added row (`layouts/dense/complete.py:1579` `_carried_eaf_baseline`), so a crossover's
  `eaf` is an exact exception. On OGS-00011, 995,632,726 associations were folded (measured,
  `complete.json` stderr).
- **The Rho Matrix's thinned rows do not depend on the Analyses.** `select_thinned_variants`
  (`layouts/dense/rho.py:63`) takes the first Dense row in each `window_bp` window by
  position. Pair *(i, j)* depends only on Analyses *i* and *j* at those rows. It is estimated
  by a nonlinear minimiser over float64 products (`rho.py:127`, `:236`). The packed strict
  lower triangle is row-major (`rho.py:455`) and stored as `float16` (`rho.py:352`), so
  Analyses appended at the end append rows to it.
- **A Clumps row depends on the whole shared axis.** An Analysis is clumped against its
  Assigned Ancestry's LD Store (`clumps.py:553` `_clump_analysis`), but whether a row is
  ambiguous depends on whether the axis also holds its reversed indel (`clumps.py:416–444`
  `identities`, `_shares_its_spelling`; ADR 0106 §6). Adding or removing an off-panel
  variant can change a kept Analysis's rows.
- **Exception tables are keyed by flat position.** A Dense table is keyed by
  `variant × n_analyses + analysis` and a CSR table by ordinal (spec §6a). Changing
  `n_analyses` re-keys every entry. `indexed_subsets.py:560` `_remap_side_table` already
  re-keys a Dense table by `index % n_analyses`.
- **The EAF Baseline is the release's.** It is a per-variant median, taken over the release's
  Analyses (`encoding/codec.py:356`). Completion carries the source's baseline rather than
  recomputing it, "so a cell decoded from the source and re-encoded here lands on the same
  code" (`layouts/dense/complete.py:1579`). The Overflow plane's baseline is per shared row,
  NaN where no Overflow association has an EAF, and completion moves it onto the completed
  axis (`layouts/hybrid/complete.py:1047` `_remapped_overflow_baseline`). `z` has one fixed
  scale (`ogquery/encoding/plan.py:429`), so only the `eaf` plan is measured from the data.
- **EAF orientation is checked against a consensus of the other Analyses, through three
  gates.** Each Analysis's EAF is compared with the leave-one-out median of every other
  Analysis (`build/eaf_orientation.py:734` `_consensus_baselines`). The comparison is
  `UNVERIFIED` when fewer than `min_overlap` variants overlap, or when either side's variance
  is below `min_variance`; otherwise it is `FAILED` when `r < 0`, else `PASSED`
  (`eaf_orientation.py:628` `correlate_frequencies`, the gates at `:644–663`). The verdict,
  `r` and `n` are recorded in `analyses.tsv`'s `eaf_orientation`, `eaf_orientation_r` and
  `eaf_orientation_n`. OGS-00011 records `method: consensus`, `reference_id:
  consensus:3245-analyses`.
- **rsID disputes are decided per routing key.** A routing key that the sources name with
  two different rsIDs is disputed. Under `drop`, every variant it reaches is left unnamed;
  under `refuse`, the build fails (`variants/routing/names.py:81`
  `_candidates_by_routing_key`, ADR 0066). Two allele orders that each agree internally are
  not a dispute, and the variant keeps the first name. The release keeps no routing keys and
  no per-source names. OGS-00011 was built under `drop` with 2,252 disputed keys reaching
  2,152 variants, and its build record lists only the first 20 keys (`build.json` stdout,
  `rsid_conflicts`).
- **The MAF and INFO floors are per Analysis.** OGS-00011 records a MAF threshold of 0.005
  for 3,241 Analyses and 0.04, 0.025, 0.075 and 0.1 for one Analysis each. It records an INFO
  threshold of 0.6 for 628 Analyses, and none (`unavailable`) for 2,617 (measured,
  `provenance.maf` and `provenance.info_score`). Each comes from the Analysis's own manifest
  row (`model/maf_policy.py`).
- **The build's inputs are recorded by path, never by digest.** OGS-00011's manifests do not
  record any of these:
  - its rsID policy;
  - its source assembly;
  - a digest of its Variant Reference (`provenance.variant_reference` is a path);
  - which LD panel completion read.

  On main, completion records `ld_panel_id`, a constant label (`eur-hg38-gpm`,
  `layouts/dense/complete.py:137`), whatever panel it was given. The registry's step records
  hold paths and arguments, and no digests:
  - `build.json`'s `inputs` lists only the work manifest;
  - its argv gives `--on-rsid-conflict drop`, `--source-assembly hg38` and
    `--variant-reference …/EUR-variants.txt.gz`;
  - `complete.json` argv gives `--ld-panel /data/opengwasdb/reference/ld`.

  A digest taken today of the file at a recorded path proves nothing about the bytes read
  then. #327 makes completion record `provenance.completion.ld_panel_digest` for the panel it
  read. It is on `orch/367-silent-errors`, not on main.
- **rewrite-release already stages, stamps and proves.** `store/rewrite.py:782`: a copy by
  `_copy_release` (`:982`), which reflinks through `copy_path` (`store/convert.py:1154`,
  `cp -a --reflink=auto`); named steps; a fresh `release_id` on every manifest (`:1017`); an
  answer-digest proof (`:1089`); and a full `validate`, all inside `OpenGWASDBStore.staging`
  (`store/open.py:748`, ADR 0043). Without `--convert-legacy`, `_refuse_version` (`:937`)
  refuses every source but 0.2.3. Behind the flag it converts a 0.2.0–0.2.2 Dense release
  (ADR 0105, #492 amendment). Its proof requires every answer unchanged. It asked
  OGS-00011's source 190 questions in 2,104 s and the staged copy the same in 2,258 s:
  142 questions, 9 ALID probes, 20 range probes, 16 Indexed Variant Subset questions and
  3 rsID misses (measured, `rewrite-release.json` stdout).
- **The answer digests cannot be remapped, and some answers are truncated.** `ogquery.digests`
  hashes whole answer arrays, which hold `analysis_index` and `variant_index`. It picks its
  questions from the release's own Analyses (`ogquery/digests.py:532`, `_spread` at `:233`).
  Its spread includes global `top_hits` questions with a limit (`digests.py:352–363`), which
  the facade truncates across Analyses (`ogquery/facade.py:983`). After a splice, the
  questions, the indices and which hits survive a limit all differ.

## Decision

### 1. One operation, two directions: `splice-release` *(owner: ruling 4; interface: this ADR)*

One engine owner, `opengwasdb/layouts/hybrid/splice.py`, does both directions in one staged
pass.

```text
opengwasdb splice-release SOURCE DESTINATION
    [--add INCREMENT]                 a Reference-Completed Hybrid built and completed for SOURCE (§3)
    [--drop ID[,ID…]]                 analysis_ids to remove
    [--source-record FILE]            the registry's attestation of facts SOURCE did not record (§3)
    [--ld-store ANCESTRY=PATH …]      exactly the ancestries in SOURCE's ld_stores (§4)
    [--ld-store-y ANCESTRY=PATH …]    exactly the ancestries in SOURCE's ld_stores_y (§4)
    [--ld-store-mt ANCESTRY=PATH …]   exactly the ancestries in SOURCE's ld_stores_mt (§4)
    [--indexed-subset NAME=PATH,POLICY …]  one per subset SOURCE carries: its variant list and overflow policy (§4)
    [--reason TEXT]                   recorded in the lineage entry, e.g. "erratum: stores#532"
    [--plan]                          check every refusal and print the maps and the work; write nothing
    [--n-workers N]                  the forked workers of every banded pass; default every usable CPU (#599)
```

```python
def splice_release(
    source: str | Path,
    destination: str | Path,
    *,
    add: str | Path | None = None,
    drop: Sequence[str] = (),
    source_record: SourceRecord | None = None,
    ld_stores: Mapping[str, str | Path] | None = None,
    ld_stores_y: Mapping[str, str | Path] | None = None,
    ld_stores_mt: Mapping[str, str | Path] | None = None,
    indexed_subsets: Mapping[str, SubsetInput] | None = None,
    reason: str | None = None,
    n_workers: int = 1,
) -> SpliceRun: ...

def plan_splice(source, *, add=None, drop=(), source_record=None) -> SplicePlan: ...  # refusals, maps, counts
```

- **A replace is a drop and an add in one invocation.** An `--add` Analysis whose
  `analysis_id` SOURCE already holds is refused unless `--drop` names it too. A replace is
  therefore one splice, one new release and one lineage entry. A **dropped-only** id is one
  in `--drop` and not in the Increment. A **replaced** id is in both.
- **What it reuses from `rewrite-release`:**
  - `refuse_destination` and `OpenGWASDBStore.staging(destination)`, so the source is never
    written and the commit takes the parent-directory lock (ADR 0043);
  - `_copy_release` (`store/rewrite.py:982`), for every file splice does not rewrite (§4);
  - the `_stamp` pattern: one fresh `release_id` and `created_at` on the root manifest and on
    the nested Dense Component's manifest;
  - `_refresh_overviews`;
  - `require_valid_staged_release`, a full `validate`.

  It does not reuse rewrite's proof, which requires every answer unchanged. It has its own
  (§8). Splice has its own version gate and stamps the two manifests for the features
  each carries (§9, §11).
- **Never in place.** The previous release stays where it is. Moving it to
  `replaced/<UTC>/` and putting the new one at the published path is the registry's job
  (ruling 2, stores#546).
- **Scope.** A Reference-Completed Hybrid release, which is what OGS-00011, OGS-00032 and
  OGS-00033 are, and a Reference-Completed Increment. An Observed-Only Hybrid, a Dense
  release and a Ragged release are refused by name. The same surgery would apply to them,
  but nothing asks for it.

### 2. The index maps *(this ADR, extending ADR 0002)*

Splice computes three maps before it writes anything, and every structure in §4 is rewritten
through them. These maps are the whole of what "under the index mapping" means.

- **`analysis_map`: old `analysis_index` → new.** Kept Analyses keep their relative order.
  Dropped Analyses have no image. Added Analyses follow, in the Increment's `analysis_index`
  order. The map is monotone on the kept Analyses.
- **`shared_map` and `increment_shared_map`.** The first maps the release's shared rows onto
  the new shared axis. The second maps the Increment's shared rows onto it. The new axis is:
  - **after an add**, SOURCE's shared axis ∪ the Increment's shared axis. A union build
    resolves each source's keys on their own (§3 refuses mixed assemblies), so this is the
    union's axis, including variants that a source routed and the fold left with no
    association;
  - **after a drop**, SOURCE's shared axis less the off-panel variants that only dropped
    Analyses observe (§6).

  Both maps are monotone, so each Analysis's Overflow `variant_index` stays strictly
  increasing. They are computed as integer arrays by `AlidIndex`
  (`layouts/hybrid/key_table.py:226`). It binary-searches the axis's sorted ALID hashes and
  confirms each hit against the ALID string, as `_build_shared_key_table` does
  (`build.py:1613`). The maps are not built through an ALID → row dict.
  `complete.py:360` `_remap_shared_axis` builds per-association Python lists, and its phase
  took 8 h 29 m on OGS-00011 (05:17:40 → 13:47:22, `complete.json` stderr, measured).
- **The Dense row map is the identity.** The Dense axis is fixed by the build's inputs
  (Context, first bullet), and §3 refuses any Increment built from other inputs.

**`analysis_index` is release-scoped, exactly as ADR 0002 makes `variant_index`.** The stable
key of an Analysis is `(store_id, analysis_id)`. **A stale index fails no check today:**

- `ogquery/analyses.py:108` `require_index` raises `UnknownAnalysisError` only for an unknown
  `analysis_id`;
- the rule `analyses.analysis_index` requires indices to cover `0..n-1` (spec §20.0).

Neither notices an index cached from SOURCE: after a splice it is still in range and names
whichever Analysis now holds it. So **every ogquery entry point that takes an
`analysis_index` must be given the `release_id` it came from, and must refuse a mismatch**.
Examples are `ogquery/rho.py:128`, `top_hits.py:250` and `indexed.py:240`. The same applies to
a `variant_index`, which an add or a drop renumbers too. The guard rides in the ogquery
release that #521 already needs (§8).

### 3. The Increment, and what it is pinned to *(owner: ruling 4, D1; ruling: review round 2; the table: this ADR)*

An **Increment** is a small Hybrid release that holds only the Analyses to add. It is built
with `build-hybrid … --increment-of SOURCE` (#522) and completed with the usual
`complete-hybrid` against the release's LD panel and ancestry. Splice checks the result
against SOURCE and refuses every mismatch by name before staging anything.

**A pin is a digest recorded when the input was read, never a resemblance, and never a digest
taken later.** Matching ALIDs, panel EAF and `on_panel` cannot establish that two
completions read the same LD matrices. Nor does a digest taken today of the file at a
recorded path establish what was read then. Each pin compares two build-time records: the
Increment's, which #522 and #327 write, and SOURCE's. **Where SOURCE recorded none, the only
trust anchor is an attestation in `--source-record`.** The registry writes it from its own
records, the owner accepts it, and it names who accepted it (stores#546). From #522 on, **every** `build-hybrid` records these facts in `provenance.build_inputs`
(`opengwasdb.layouts.hybrid.increment`): `variant_reference_sha256`,
`reference_panel_sha256` (each `null` for an input not given), `rsid_conflict_policy`,
`build_rules`, each Analysis's effective `source_assembly`, and `rsid_disputes` (the count of
disputed routing keys and every variant they reach, §7). Completion carries the block.
Splice:

- accepts an attested key only when SOURCE records none;
- refuses it when SOURCE records a different value;
- refuses outright when neither SOURCE nor the attestation gives a value;
- copies every attested key and value into the lineage entry (§9).

| Pinned | SOURCE's anchor | The Increment's record | What refuses a mismatch |
|---|---|---|---|
| Variant Reference | `build_inputs.variant_reference_sha256`. A release built before #522 records none (`provenance.variant_reference` is a path): the attested `variant_reference_sha256` | its sha256, recorded when #522's build reads it | digest equality. The completed Dense axes are also compared ALID for ALID, through `dense_to_shared` and the shared ALID sidecar, as a consistency check |
| Reference-panel selection (`build.py:744`) | `build_inputs.reference_panel_sha256`. Before #522: the attested `reference_panel_sha256` (OGS-00011's would be `null`: its build took no `--reference-panel`, argv) | its sha256, or `null`, recorded by #522 | equality. This fixes which Dense rows are reference rows and which completion added, which decides imputation inputs and crossover placement |
| LD panel | `provenance.completion.ld_panel_digest` (#327, on main since #515). A release completed before it: the attested `ld_panel_digest` | `ld_panel_digest` (#327). An Increment completion that records none is refused (Consequences) | digest equality, plus equality of `ancestry`, `method`, `min_cor` and `pca_thresh`, and a bitwise-equal `eaf_reference` and `on_panel` as consistency checks |
| Store Encoding: `z` kind and scale | `manifest.encoding` | the same; `se` and `eaf` exact | `z`: equality. The Increment must carry `eaf` exactly (`float32`, or `absent` when no added Analysis has EAF) and `se` exactly: its `se` plane is `float16`, which a `float16` release stores as it is, and for a release whose `se` is `int8_residual` it carries **`se_exact`** beside it, `float32`, in the Dense Component and the Overflow, the value a union build codes from (*#522, after the real-data splice failed #355's rule*: a `float16` value is not exact). So splice codes each new cell once, under the release's plan (§5): into an `int8_residual` `se`, from `se_exact`, with each added Analysis's own fit *(owner: ruling 10, 29 Nov 2026)*. Splice refuses an Increment of such a release that carries no `se_exact` |
| Reference assembly, chain file, Association Coverage | `reference_assembly`, `provenance.chain_file`, `association_coverage` | the same | equality |
| Effective source assembly, per Analysis | not recorded. For OGS-00011: the attested `source_assembly`, `hg38`, which applies to every row because the work manifest has no `source_assembly` column and the CLI default was `hg38` | each added Analysis's effective assembly, from its manifest row or the default, recorded per row by #522 at admission | every SOURCE and every added Analysis must have the Store's reference assembly as its effective assembly. Otherwise splice refuses: a union build drops a key declared under two assemblies (`key_table.py:448`), and a splice cannot find such keys afterwards. `--source-assembly` alone is a default, not a per-row record, so it is never accepted as one |
| `format_version` | 0.3.0 without a collision record or 0.3.1 with the record | 0.3.1 with a whole collision record | both are in the 0.3 series, and each Dense Component is 0.3.0 (§9, §11) |
| Build rules *(owner, 29 Nov)* | `build_inputs.build_rules`: the Admission rule set (`admission/16`, which moves with every Admission rule, #410's assembly gaps and #325's lift collisions among them) and the build's own rule versions (`effect_consistency/1`, #510; `unassociated_off_panel/1`, #257). Before #522: the attested `build_rules` | the same, recorded by #522 | equality. A release built before a rule moved is spliced only with an attestation of the rules it was built under, and never into a release built under others: the two would admit or drop different rows and not be one build's. Splice carries no rule for old debt |
| rsID conflict policy (ADR 0066) | `build_inputs.rsid_conflict_policy`. Before #522: the attested `rsid_conflict_policy` | the same, with the count of disputed keys and every variant they reach (§7) | equality |
| EAF orientation | `provenance.eaf_orientation` (`min_overlap`, `min_variance`, `allow_unverified`) | the same settings | equality of the settings. Each added Analysis is verified against SOURCE's EAF Baselines (D1, below), so the Increment's `method` is `reference_panel` with `reference_id: release:<id>`, never SOURCE's `consensus` |
| The release built for | — | `provenance.increment_of` (`store_id`, `release_id`), written by `--increment-of` | its `release_id` is SOURCE's: D1 verified the Increment against that release's baselines |
| Ancestry filter | each row's `assigned_ancestry` | the same | **refused when the add or the drop changes whether the fallback applies** (below) |
| Clumping references | the Clumps group's `clumps` attribute: `ld_stores` and optional `ld_stores_y` and `ld_stores_mt` (ADRs 0106 §4 and 0109 §5) | none needed | the `--ld-store`, `--ld-store-y` and `--ld-store-mt` maps must supply exactly the ancestries and identities SOURCE recorded for each. An omitted Y or MT key records no Stores of that kind |
| Rho settings | `rho` attributes (`window_bp`, `z_thresh`, `min_nulls`) | none needed | not inputs: splice reads them from SOURCE |
| MAF and INFO floors | per Analysis, `provenance.maf.analyses[]` and `provenance.info_score.analyses[]` | per Analysis | not pinned. They are per Analysis (Context). Each added Analysis's comes from its own manifest row, which is what a union build would apply. Splice carries the entries |

**The ancestry filter: refused wherever the fallback would change** *(ruling, review round 2)*.
`derive_impute_analysis_ids` imputes every Analysis when no row of the final membership carries
`assigned_ancestry` (`ancestry_filter.py:82`). An add can therefore switch SOURCE's fallback
off, and a drop can switch it on, for the kept Analyses as well as the added ones. Splice
refuses when the fallback applies to SOURCE's rows but not to the final membership (kept rows
plus the Increment's), or the other way round, and *(#522)* when it applies to the Increment's
own rows and not the final membership's, or the other way round. Where none of the three
differs, the rule an Increment's completion applied to its own rows is the rule over the
final membership, row for row (it reads only the fallback and each row's own ancestry), so
completion is unchanged and no impute set is passed to it. OGS-00011's rows carry
`assigned_ancestry`, and the first increment adds rows that do too, so it never trips this.

**EAF orientation: verified against the release's EAF Baselines** *(owner, review: D1 = A;
ruling, review round 2)*. `--increment-of` verifies each added Analysis against SOURCE's stored
`eaf_baseline`, the per-variant median of every SOURCE Analysis's EAF, in logit space
(`encoding/codec.py:356`). It records `reference_id: release:<SOURCE release_id>`, and costs a
read of the baselines. A union build's leave-one-out consensus (`eaf_orientation.py:734`)
differs from this reference in three ways:

- it includes the other added Analyses;
- it excludes any Analysis the same splice drops (a replaced Analysis's earlier version is in
  SOURCE's baseline);
- it is a median of frequencies at sites where at least two other Analyses report one, while
  the baseline counts any site where one SOURCE Analysis does.

**So a verdict can differ from a union build's through any of the three gates, not only near
`r = 0`.** The overlap `n` differs, so one reference can pass `min_overlap` where the other
does not. The variance differs, so the same holds for `min_variance`. And the sign of `r` can
differ (`eaf_orientation.py:628`, `:644–663`). Under `allow_unverified: false` an
`UNVERIFIED` added Analysis is refused at its build, as in any build. The evidence goes in
`analyses.tsv`, not only in provenance: each added Analysis's row records the verdict, `r` and
`n` it got against `release:<id>`, in `eaf_orientation`, `eaf_orientation_r` and
`eaf_orientation_n`. Kept Analyses keep SOURCE's three columns, because a splice does not
re-verify them. A union build would recompute them against a consensus that includes the
added Analyses. This is permitted difference 5 (§8a).

Splice also refuses:

- an `--add` id already held and not also dropped, or a duplicate id;
- a `--drop` id that SOURCE does not hold;
- a splice that would leave no Analysis;
- *(owner: ruling 10, 29 Nov 2026, replacing the outright refusal of an add into an
  `int8_residual` `se`)* an added Analysis that cannot be coded into such a release's plane,
  or fails a build's per-Analysis SE gate under its frozen range, by name, with the gate and
  the measured value (§5): one with an SE at a cell that has no EAF, since a residual is
  coded and decoded against the cell's EAF (ADR 0037 §3); one too few or degenerate cells
  fit; one whose observed SEs held as exact exceptions exceed `SE_EXCEPTION_BUDGET` of its observed
  SEs, imputed cells counted in neither; or one whose worst relative SE error exceeds `SE_RELATIVE_ERROR_BUDGET`. The owner's real-data base proved the
  case: its builder chose `int8_residual` at 1.0 for a 20-Analysis B, which the outright
  refusal turned away. A `float16` release is unchanged: an added SE is carried exactly;
- a release whose `eaf` is `absent` when the Increment carries EAF, which would otherwise be
  dropped silently.

### 4. What splice rewrites, structure by structure *(this ADR; ruling, review round 2)*

`a` is old `analysis_index`, `A(a)` is `analysis_map`, `S(v)` is `shared_map`, and `n′` is the
new Analysis count. "Carried" means the kept bytes are copied without decoding.

| Structure | How splice writes it |
|---|---|
| Dense planes `z`, `se`, `eaf`, `imputed` (spec §10) | Column surgery: kept columns are carried, code for code, to column `A(a)`, and the Increment's columns are appended. Shards are [100000, 1024] (spec §10a), and a shard file is rewritten only when one of its columns changes. An add-only splice rewrites only the last shard column. A drop rewrites every shard column from the first dropped index onward, and at worst the whole plane. Shard files splice does not touch are reflinked |
| Dense exception tables `z_overflow_*`, `eaf_exception_*` (spec §6a) | A kept key `v·n + a` becomes `v·n′ + A(a)`. A dropped column's entries are removed. The new columns' entries are merged in. Since `A` is monotone, the kept order holds and the merge is one streaming pass |
| Dense `eaf_baseline` | Carried at every row (§5), **NaN where SOURCE's is NaN** *(amended by #522, 29 Nov 2026)*. On a panel-added row that matches the union, as union completion leaves it (`dense/complete.py:1579`), and an added cell there is an exact exception. On a reference row SOURCE leaves undefined, a union build computes a baseline from the Increment's frequencies there; splice holds each added cell there exactly instead, within half a step of the union's decoded value: permitted difference 2. The ADR first had splice compute that baseline, on the premise that the pinned reference-panel selection tells the two kinds of row apart; nothing a release records does (no completed Dense row says completion added it; `source_alid` is the ALID on both, measured on the Trial Store), so the row cannot be classified, and holding the value exactly is the one choice that is never a guess |
| Panel crossovers in the Increment | **Match the union.** An Increment observation on a panel-added row is coded as union completion's fold codes it (`hybrid/complete.py:803`, `:844`): an observed cell against the Dense baseline, which is NaN there, so its `eaf` is an exact exception |
| `eaf_reference`, `on_panel` | Carried unchanged. They are proven equal to the Increment's (§3) |
| `se_coefficients[n, 2]`, both components | Kept rows filtered, byte for byte; each added Analysis's row appended, fitted at the splice from its own cells (§5, ruling 10). Absent under `float16` |
| `se` under `int8_residual`, and `se_exception_*` | Kept codes carried and kept keys re-keyed, as for every plane. An added cell is coded once, at the splice, from the Increment's exact SE, its `se_exact`, against the EAF the spliced release decodes there (its code under SOURCE's baseline and step, or on an imputed cell the panel's, `eaf_reference`) and its Analysis's new row; an out-of-range residual is an exact exception, merged into the table in key order. The Dense manifest's `completion.se_exceptions` record gains each added Analysis's entry, counted from those codes (ruling 10). On every splice, a drop's included, its `over_budget`, a list of ids, is taken again over the entries it keeps; a record whose `analyses` is not a list of entries is refused before anything is staged *(#522 fix round 4)* |
| Overflow CSR `offsets`, `variant_index`, `z`, `se`, `eaf` (spec §11) | Segment surgery: kept segments in `A` order, with `variant_index` → `S(v)`; then the Increment's segments with `increment_shared_map`. Exception tables re-keyed by the new ordinals |
| Per-variant N: the Dense `n` grid and the Overflow `n` plane (ADR 0117) *(#587)* | The grid holds a column for each `variant_level` Analysis only: a kept one's column is carried code for code, a stored shard of rows at a time, under `A(a)`, and an added one's appended after them, as the Increment holds it; `encoding.n_grid.analysis_index` is rewritten to match. The plane is written by its one writer (`write_sample_size_plane`) from the kept and added `variant_level` segments, every other segment holding the missing code. A release left with no `variant_level` Analysis declares neither (`encoding.n` and `n_grid`, both or neither). `provenance.sample_size`'s lists are filtered and appended as they are: a side without one holds no such Analysis. The cell proof compares each kept column and segment's N with SOURCE's; where every Analysis keeping N was dropped, the answer proof sets aside SOURCE's `n` and `n_basis` keys only after proving each row's was its Analysis's `sample_size` (`analysis_level`), which a release declaring no N does not answer as a key |
| Overflow `eaf_baseline` | Moved onto the new axis through `S`, as `_remapped_overflow_baseline` does (`layouts/hybrid/complete.py:1047`). A row where SOURCE's is NaN, including every off-panel variant only the Increment observes, takes the baseline computed from the Increment's exact Overflow `eaf` there, which is what a union build computes. A row left with no Overflow association after a drop becomes NaN |
| `ragged/by_variant/` (spec §11.1) | Rebuilt from the new CSR by its owner, `layouts/ragged/by_variant.py:480` `build_variant_index`. It is derived and variant-ordered, and a rebuild is simpler than a merge (13 m 29 s on OGS-00011's completion, measured, stderr 16:03:57 → 16:17:26) |
| Shared axis: `variants.tsv.gz` and `.tbi`, ALID, position and `source_alid` sidecars, rsID index (ADR 0105) | Rewritten for the new axis (§2) by `variants/axis.py:118` `write_variant_axis`. Names merged by §7 |
| `dense_to_shared.npy` | Values remapped through `S`. Still strictly ascending, because `S` is monotone |
| Top-Hit Index tiers, both components (spec §18) | Rebuilt from the spliced planes by their owners: `layouts/dense/top_hits.py:307` `build_top_hit_indexes` and `layouts/ragged/top_hits.py:155` `build_ragged_top_hit_indexes`. The tier writer regenerates `analysis_offsets` from the rows it writes (`opengwasdb/top_hits.py:148`), so no offset is remapped. A tier is a function of each Analysis's own cells, so every kept Analysis's slice comes out identical under `A` and `S`. *(1 Jan 2027: except its `se` where `rescale-effects` (ADR 0122) wrote SOURCE, which rounded each copy apart from its plane, by up to 4e-7. So the kept rows' tier `se` is then set to SOURCE's own, a tier at a time, where each kept row is SOURCE's hit: the same Analysis, variant and `z`, its `se` within `top_hits.se`'s 1e-6. Any other tier stands as rebuilt, for the proof to judge.)* An added Analysis's tier `eaf` is the value the spliced plane decodes. The single-worker Dense rescan after the fold took 1 h 16 m in OGS-00011's completion, so splice runs it with workers |
| Clumps (spec §18.1) | **Every Analysis is clumped again**, kept and added alike, by `clumps.clump_store` against the pinned LD Stores and any recorded Y and MT Stores. A kept row cannot be carried, because its ambiguity depends on the whole shared axis (Context). Clumping all of OGS-00011 took 591 s (measured, `completion-clump.json`). The tier writer replaces the whole tier group, and the Clumps with it (spec §18.1), so this runs after the tiers. The `clumps` manifest entry is written last, as ADR 0106 §10 requires |
| Rho Matrix (`dense/data.zarr/rho`) | **Kept pairs are carried byte for byte**: the packed `float16` triangle and `n_null` are re-packed to the kept rows and columns, without decoding. The proof compares those bytes with SOURCE's (§8b). Pairs involving an added Analysis are estimated by `rho.py`'s estimator at the release's thinned rows and appended. That reads every kept Analysis's `z` at those rows. `overflow_only` is remapped through `A`, plus the added Analyses that have no Dense observation. It is not a full rebuild, so no kept pair is re-estimated |
| Indexed Variant Subsets (spec §10b) | Rebuilt by `build_indexed_subset` (`layouts/dense/indexed_subsets.py:1290`) from the spliced grid, with the release's variant list and overflow policy. The subset records only `input_sha256`, its counts and a 20-ALID sample of the overflow-only ALIDs (`:951`). It does not record the list's path or the `--overflow-only` policy. Those are in the registry's step record. For OGS-00011, `completion-indexed-subset-hm3.json` argv gives `--variant-list /data/opengwasdb/reference/hapmap3-hg38/hm3.grch38.alid.txt --overflow-only skip`. Each `--indexed-subset` supplies both. Splice refuses a list whose sha256 is not the recorded `input_sha256`, which was taken at build time. It also refuses a `refuse` policy where the subset recorded overflow-only ALIDs (`overflow_only_count` > 0; 10,820 for OGS-00011's `hm3`). A subset plane is a re-keyed copy of the grid's codes (`:560`), so kept rows come out identical |
| `completion_quality` (`dense/index.sqlite`) | Kept rows renumbered through `A`, the Increment's rows inserted with their new index. PK `(analysis_index, block_id)` (`completion/schema.py:27`). The table keeps SOURCE's columns: where SOURCE was completed before #587, the Increment's two audit columns are left out, with a warning. A table either side lacks, one with a single audit column, and any other difference in a column's definition are refused before the plan reads a plane |
| `analyses.tsv` (spec §7a) | Kept rows renumbered, the Increment's rows appended, each with its own EAF-orientation evidence (§3). `n_hits_*` recounted from the spliced tiers by the recount owner (`store/top_hit_counts.py:90`), so ADR 0107's rule holds by construction. `n_loci_5e8` and `n_unclumped_5e8` come from the new Clumps |
| Manifests (root and `dense/`) | `n_analyses`, `n_variants`, the `hybrid` counts, `ragged.by_variant` and completion totals recomputed. Per-Analysis provenance lists (`maf.analyses`, `info_score.analyses`, `eaf_orientation.analyses`, `completion.se_out_of_range.imputed`) are filtered and appended by `A`. `lineage` is appended (§9) |
| `overview.html` | Regenerated (`overview.write_overview_html`) |

### 5. The encoding plan and baselines are the release's, and are never re-derived *(this ADR; owner, review: D2 = A)*

**Splice codes every new cell under the release's plan and against its EAF Baselines. It
never re-derives either for the union**, not even where SOURCE leaves a Dense baseline
undefined: an added cell there is held exactly, as an exception (§4, as amended by #522).
The cost is that a later splice's D1 has no baseline at such a row, as SOURCE had none.

- **Every plan splice accepts can hold any value.**
  - A `z` beyond `int16_fixed`'s range, and an `eaf` residual beyond the range, become exact
    exceptions.
  - An `se` above 65,504 is stored as missing and counted, under every plan (ADR 0068).

  The plans that cannot hold a new Analysis are refused in §3. No value is ever clipped.
- **Re-deriving would rewrite the kept Analyses.** A new baseline re-points every carried
  `eaf` code. The release keeps no source floats, so each kept cell would be decoded and
  quantised a second time, and the kept answers would change. It would also cost a full `eaf`
  re-encode of both components (`Encode eaf: done in 1h42m` for the Dense plane at OGS-00011's
  build, measured, `build.json` stderr).
- **Completion already made this decision** for the same reason: it carries the baseline and
  never refits a kept Analysis's `se_coefficients` (ADR 0037 §3, ADR 0078).
- **An added Analysis's `se`, into an `int8_residual` release** *(owner: ruling 10, 29 Nov
  2026)*. The plane is the release's and its `residual_range` is frozen, never chosen again;
  only the new Analysis's own model is new. Its `se_coefficients` row is fitted by the
  build's owner (`encoding.se.fit_each_analysis`: the build's per-Analysis sums and
  `solve_log_se`) from its own **observed** Dense and Overflow cells, as a build fits it: a
  build has no imputed cell, and completion never refits (ADR 0037 §3, ADR 0078), so an
  imputed SE, which lies on slope −½ by construction (`median(se·√het)/√het`), is never in a
  build's fit and is not in this one *(#522 fix round 4)*. It is the Increment's exact SE
  against the EAF the spliced release decodes at each cell. The fit is at the splice, not in the
  Increment build, because that EAF first exists there: it is the code splice makes under
  SOURCE's baseline and step, and an Increment build has only the exact value, which no
  reader of the spliced release decodes. The Analysis must pass a build's per-Analysis
  tests under the frozen range (ogquery's constants): the exact exceptions among its
  *observed* SEs within `SE_EXCEPTION_BUDGET` (2%) of them *(amended by the owner,
  31 December 2026)*, and its worst relative SE error, each decoded SE against the
  Increment's exact one, within `SE_RELATIVE_ERROR_BUDGET` (1%), measured on every cell the
  plane codes, imputed ones included. Under any range
  a build chooses the second holds by construction (at most `expm1(r/254)`, 0.79% at 2.0);
  it is measured and recorded all the same. The plane-wide byte comparison against
  `float16` does not apply: the plane exists. A failure is refused before anything is
  written (§3). Each added Analysis's row, its SE count, exceptions and exception fraction,
  over all its cells and over its observed ones, and its worst relative error go into the splice report and the lineage entry's `se_fit` (§9).
- **The exact SE an added Analysis is coded from** *(#522)*. An ordinary build holds every
  SE at the source's `float32` until its plan is chosen, because a residual plan's exact
  exception is that value (#355, spec §6a); an Increment's plan is `float16`, so it would
  narrow them. For a release whose `se` is `int8_residual` it keeps them instead, as
  `se_exact`: the build's `float32` Dense scratch plane is kept rather than deleted when it
  is narrowed, and the Overflow writer writes its held `float32` SEs beside the `float16`
  plane. Its completion carries them: observed cells as they are, each kept fill at its
  `float32`, each crossover's with its observation. The `se` plane is `float16(se_exact)`,
  the bytes it held before. Splice reads `se_exact` for every added SE, so each residual
  code, each exact exception and the fit come from the value a union build codes from; an
  exception holds that value bit for bit, never a `float16` rounding, which #355's
  validation rule would refuse. The real-data splice at `ab9c3270` was refused by it, its
  Overflow's exceptions 73.66% `float16`-exact.
- **The `se` bound** *(ruling 10)*. An added SE decodes within **half the release's `se`
  step in log** (`r/254`) of the Increment's exact value (`se_exact`), plus the decoded
  `float32`'s own spacing: the codec's half step, not the gate's 1%. The half step is what
  the coder guarantees for every coded cell, so a wrong coefficient row or code fails it;
  1% would admit an error several steps wide. Both proofs use it (§8b): the cell proof on
  every added cell against `se_exact` (`codec.decoded_se_differs`), and the answer proof on
  `se` and on `beta` (``z · se``, with its own rounding) against the Increment's own
  answers, which decode its `float16` plane, so that rounding is allowed there as well. An
  exact exception decodes to `se_exact` exactly.
- **The bound, and why it counts as equivalent** *(owner, review: D2 = A)*. Kept Analyses'
  answers never change. A new `eaf` cell is within half a residual step of its exact value,
  as in any build. A union build may code the same value against another baseline, and under
  another measured `residual_range`. So the two decoded values differ by at most **the sum of
  both builds' half-steps**: `r_splice/254 + r_union/254` in logit, where each `r` is that
  build's own recorded `residual_range` (step `r/127`). The same bound holds between a kept
  cell and the union build's code for it. At OGS-00011's ±1.0, splice's half-step is 0.0039.
  The union's term is measured, never assumed: the equivalence test reads `R_union`'s
  recorded range (§8a). Splice records each added Analysis's exception share, and reports it
  against ADR 0037's 2% budget without enforcing it, as completion does (ADR 0078).

### 6. Variants after a drop: those only dropped Analyses observed are removed *(this ADR; ruling, review round 2)*

A drop removes from the shared axis every off-panel variant that a dropped Analysis observed
and no kept Analysis observes. Dense rows never leave: the Dense axis comes from the build's
inputs. An add removes nothing, and its axis is the union's (§2).

**After a drop, this is a permitted difference from a rebuild of the kept Analyses, not an
equality.** A union build puts every resolved key on the axis before admission, and the fold
can then discard all of a key's associations (`build.py:926`, `:1613`, `:1496`). The release
does not record which Analysis's source routed a variant that ended with no association. So
the two axes can differ in two ways:

- **A pruned variant that a rebuild keeps.** Only dropped Analyses observed it, but a kept
  Analysis's source also routed it without an admitted association.
- **A carried orphan that a rebuild drops.** SOURCE held it with no association at all, and
  only a now-dropped Analysis's source routed it. Splice never removes a variant that no
  dropped Analysis observed.

Both are permitted difference 8, with a fixture case for each (§8a).

Consequences:

- A drop renumbers the shared axis, so every sidecar and `dense_to_shared` is rewritten.
  That machinery is the add's, run in reverse.
- A defect removal leaves no variant behind that only the removed Analyses observed, which
  a reader would otherwise find with an empty PheWAS. Keeping such variants would pass
  `validate`: no rule requires an off-panel row to have an association. It was rejected
  because the release would then claim variants that, as far as it records, only the removed
  Analyses observed.

### 7. Variant names at the merge *(this ADR; ruling, review round 2; supersedes part of ADR 0066 for a splice)*

ADR 0066 decides disputes per routing key, from every source's names. A splice has only each
release's final name per variant, plus, from #522 on, the Increment's record of how many
routing keys its sources disputed and every variant those keys reach (`rsid_disputes`,
spec §2c): the variants, not the keys, which is what §7 decides by. A blank (`.`) in SOURCE means either that no source
named the variant, or that its sources disputed the name and the build withheld it (2,152 such
variants in OGS-00011). Nothing in SOURCE says which: its build record lists only 20 disputed
keys. Recovering the names would mean re-reading every source: Pass 1 took 7 h 00 m on
OGS-00011, measured.

So splice decides per variant, by ALID:

| SOURCE's name | The Increment's | Splice writes | Against a union build |
|---|---|---|---|
| `rsA` | `rsA` | `rsA` | the same |
| `rsA` | blank, not a recorded dispute | `rsA` | the same: the union's harvest takes the first non-empty name |
| `rsA` | blank, a dispute the Increment's build recorded | blank (both built under `drop`; an Increment built under `refuse` has no disputes) | the same: the key is disputed in the union too |
| `rsA` | `rsB` | blank under `drop`; refused under `refuse` | the same, unless the two names came through opposite allele orders that each agree internally, where the union keeps the first name: permitted difference 6 |
| blank | `rsA` | `rsA`, unless SOURCE's record lists a dispute reaching the variant; blank for a SOURCE that records no disputes (built before #522), or whose record says its kept rows' disputes are unknown *(#522, real-data round 1; fix round 8)* | the same: a SOURCE blank no recorded dispute reached is one no SOURCE source named, and the union names it. A SOURCE that records none cannot tell its blanks apart, so its blank stays: permitted difference 6 |
| (variant new to the release) | `rsA` or blank | the Increment's | the same: only the Increment's sources name it |

**The asymmetry is deliberate** *(ruling, review round 2)*. Against an Increment blank,
SOURCE's name is kept: an Increment's sparse names must not strip OGS-00011's. Against an
Increment *dispute*, it is withheld, as a union build withholds it. Telling these apart is why
#522's Increment build records every variant its disputed keys reach, and their count, not
only a sample of 20 keys.

**Where this differs from ADR 0066, and why it is superseded here.** ADR 0066 keeps the first
name when two allele orders each agree internally but differ from each other. A splice cannot
see allele orders, so it withholds that name. And it fills a SOURCE blank only where SOURCE's
build recorded which of its blanks were disputes (#522): a SOURCE that records none keeps
its blank, which may be a withheld dispute. Both lose a name and never give a disputed one.

**The splice's own dispute record** *(#522, fix round 8)*. A spliced release is a later
splice's SOURCE, so its `rsid_disputes` must answer the same question a build's does: which
of its blanks may be a withheld name. It lists every variant SOURCE's record and the
Increment's list, and every row this merge withheld a name at (`rsA` against `rsB`): a
union of all three builds withholds or names those first-come, and never takes a later
Increment's name there. Where SOURCE recorded no disputes, the record says so
(`kept_unknown`), and a later splice keeps the kept rows' blanks exactly as it keeps a
legacy SOURCE's. Without that flag the record would read as complete, and a second splice
would fill a legacy release's withheld disputes with a disputed name.

**`source_alid`.** None means one of two things: the release did not observe the variant
(a panel row only), or two source variants collided onto it (ADR 0105 §8; `note_origin`).
The sidecar writes both as `NONE`, so **every build records its collided rows**
(`build_inputs.source_alid_collisions`, spec §2c) *(orchestrator's ruling, 30 Nov 2026;
#522 fix round 10)*: the variants its routing reached from two different origins, read from
the map the shared table is written from, so it names exactly the rows written none for
that reason. The rows are a sidecar beside the Variant Table, the manifest holding only its
count *(fix round 11: a mixed-assembly build can collide millions of rows, which a
manifest list would carry into every `open_store`)*. A resumed build records the same rows,
and completion carries the record, renumbered by ALID. The merge and the names proof read
it, each by its own path, the merge loading it once per splice:

| SOURCE's `source_alid` | The Increment's | Splice writes |
|---|---|---|
| `x` | `x` | `x` |
| `x` | `y` | none: two source variants collided |
| `x` | none, a collision the Increment recorded | none: its sources collided there, and so do the union's |
| `x` | none, not recorded | `x` |
| none, a collision SOURCE recorded | `x` | none: SOURCE's sources collided there |
| none, not recorded | `x` | `x`, listed as a change |
| none | none | none |

A value against an unrecorded none is no collision: the release that observed the variant
names its source, as the union does *(real-data round 1: a merge that called it a collision
blanked 1,069,999 rows of the real-data splice)*. A recorded collision stays none even where
QC then dropped its every cell, which leaves no observation behind: that is the case the
record exists for (fix round 8 review).

**An Increment must carry a whole record**, and the splice refuses one without it by name
before anything is written, as for `se_exact` and `rsid_disputes`. A present record that is
`null` or malformed is refused too, never read as absent. The spliced release records
SOURCE's collisions at the rows it keeps, the Increment's, and every row the merge itself
collided (two values), so the next splice reads a record too; a drop keeps the kept rows'.

**A SOURCE built before the record** falls back to inference from observation for its own
rows: a none at a row it observed (a Dense cell it holds and did not impute, or an Overflow
association) is a collision, and a none at a row it holds only as a panel row is not. The
splice report records which (`names.collisions`: `"inferred"`, `"partly inferred"` for a
partial record, else `"recorded"`). The release it makes keeps the Increment's record and
the merge's own collisions, and marks SOURCE's kept rows unknown (a *partial* record, like
`kept_unknown` for disputes): the rows only the Increment brought, and every recorded
collision, stay decided by the record, and a later splice infers only for SOURCE's kept
rows *(fix round 11)*.

**The inference has one named limit, and it is SOURCE's:** where a legacy SOURCE's sources
collided at a variant whose every cell was then dropped, it holds a none with no
observation there, so the merge reads it as panel-only and takes the Increment's value
where the union keeps none; nothing in such a release can show it. Those rows of SOURCE
stay inferred, in every release spliced from it, until SOURCE is rebuilt, and nothing
more: an Increment's collisions are recorded, and kept, whatever SOURCE is. A collision
needs a lifted source (an unlifted site names its own ALID). The owner's real pair has
none: its 25 Analyses record `hg38`, and neither release's sidecar holds a single `OTHER`
row (R_B: 12,589,480 own and 3,597,577 none; the Increment: 11,756,759 own and 3,596,388
none; `diag/sidecar_states.py`), so no collision of either kind is possible there. That is
an argument from the recorded states, not a union comparison; the real-data §8a
comparison's `source_alid` result is to be added here when the run finishes.

**A drop cannot undo a withheld or collided state.** A name that a now-dropped Analysis's
source made ambiguous stays absent, for the reason above.

Splice lists every variant whose name or `source_alid` it changes, and every SOURCE blank it
kept against an Increment name (§12).

### 8. Equivalence: what is proven, where, and the differences permitted *(this ADR; owner, review; ruling, review round 2)*

Three proofs. None is a second full OGS-00011 build.

**(a) The equivalence test, on a small Trial Store, in the test suite and gating #522's
merge.**

1. Build B, complete it and run the post steps: that is `R_B`.
2. Build an Increment for I, complete it, and splice it into `R_B`: that is `R_splice`.
3. Separately, build and complete B ∪ I from scratch: that is `R_union`.

Compare every structure exhaustively, keyed by `analysis_id` and ALID. The two must be
**identical** except for the permitted differences below. Each one has a fixture case that
produces it, and the test asserts the difference is exactly the one named.

| # | Permitted difference | Fixture case |
|---|---|---|
| 1 | `analysis_index` order: the union orders by manifest row, splice appends | I's manifest rows interleaved with B's |
| 2 | `eaf` codes, and therefore exception-table membership: decoded values within `r_splice/254 + r_union/254` (§5), with both ranges read from the releases. The same applies to `eaf` in tiers and Indexed Variant Subsets, and to the Dense `eaf_baseline` at a reference row SOURCE leaves undefined (§4, #522) | a variant where I's EAFs move the union median; a reference row only I observes with EAF |
| 3 | the `eaf` plan, where the union measures another `residual_range`. Splice keeps `R_B`'s. (`z`'s scale is fixed, `ogquery/encoding/plan.py:429`, so it cannot differ) | an I whose EAF residuals make the union's measured range differ from `R_B`'s, with the two ranges recorded |
| 4 | Rho values of pairs involving an added Analysis, and of kept pairs, against `R_union`: within a bound of **0, bitwise**, on the Trial Store and on real data *(orchestrator's ruling, 29 Nov 2026: measured on the owner's real-data run at `80f65772`, B = 20 OGS-00011 Analyses and I = 5, 0 pairs differ and the largest difference is 0.0; a real-data difference fails and reopens it)*. `n_null` exact. The estimator is a nonlinear minimiser over float64 products (`rho.py:127`, `:236`), so no ulp bound follows from summation order. Kept pairs equal `R_B`'s byte for byte | B wide enough that the union's products block differently |
| 5 | EAF-orientation evidence: `analyses.tsv`'s `eaf_orientation`, `eaf_orientation_r`, `eaf_orientation_n`, and `provenance.eaf_orientation`, for every Analysis. An added Analysis's verdict may differ through the overlap gate, the variance gate or the sign (§3). Kept Analyses keep `R_B`'s | an I whose overlap with `R_B`'s baselines clears `min_overlap` while its leave-one-out overlap in the union does not, and one where the variance gate decides |
| 6 | names: two names that agree within opposite allele orders are withheld, and the blank of a SOURCE that records no disputes stays blank (§7) | one opposite-order pair, one dispute recorded by I's build against a name in B, and one I blank that is not a dispute; a blank in B that I names and no B source named is named, as in the union, since R_B records its disputes (#522), and so are the one-sided rows of `source_alid` and name, each observed and named on one side only. A row B and I name two ways, which the union names first-come, is withheld and must be on the splice's dispute record; a `source_alid` none at a row the release observed (a collision, planted in copies, since a GRCh38 build cannot reach one) stays none *(#522 fix round 8)* |
| 7 | `release_id`, `created_at`, `lineage` | every run |
| 8 | (drop only) off-panel orphans: a pruned variant a rebuild keeps, and a carried orphan a rebuild drops (§6) | a variant observed only by D and routed without admission by a kept Analysis, and an association-less variant routed only by D |
| 9 | *(owner: ruling 10)* `se`, where either release's is `int8_residual`: decoded SEs within **both releases' SE error bounds** in log (an imputed cell's with each release's input bound where the inputs differ, below), so `se_coefficients` and codes may differ, an added Analysis's and a kept one's (whose cells decode against each release's EAF). A release's bound is its residual half step (`r/254`), plus each decoded `float32`'s spacing (an added SE is coded from `se_exact`, #522, so no `float16` rounding enters it); a `float16` plane's own rounding. The union's `se` plan may differ too, another range or `float16`: permitted, and recorded. Kept SE stays `R_B`'s byte for byte | R_B `int8_residual`, SEs that follow the EAF; the union chooses its own plan (on the Trial, as on the owner's real data, the same kind and range) |

**Cases where splice matches the union, and how:**

- **Variant axis after an add.** It is SOURCE's axis ∪ the Increment's (§2), which includes
  each side's association-less resolved keys, as the union's does. Fixtures: an off-panel
  variant that only I observes and that sorts between two of B's; a panel crossover in I; a
  column move past a shard boundary; a `z` beyond `int16_fixed`'s range; and an
  Overflow-only Analysis. (The fixture "a key I routes but whose associations its fold
  discards" is dropped, 29 Nov: after #257 such a key leaves both axes, so no build holds
  it.)
- **Dense and Overflow baselines, and crossovers.** Overflow rows that SOURCE leaves
  undefined take the Increment's baseline. Dense rows SOURCE leaves undefined stay NaN, and
  added cells there are exact exceptions: on a panel-added row as in union completion, on a
  reference row as permitted difference 2 (§4, #522). Fixtures: an EAF-bearing variant that
  only I observes on a reference row, one on an off-panel row, and one I crossover on a
  panel-added row.
- **Clumps.** They are re-clumped from identical tiers on an identical axis, so they are
  identical. Fixture: a reversed indel that only I observes, which makes one of B's rows
  ambiguous.

**Cases splice refuses:**

- **Mixed source assemblies** (`key_table.py:448`). Fixture: an I row whose effective assembly
  is hg19, into a B whose rows are hg38.
- **A change in the ancestry fallback** (§3). Fixtures: an I whose rows carry
  `assigned_ancestry` into a B whose rows carry none; and a drop of the only B rows that carry
  it.
- **An unanchored pin** (§3). Fixture: an I whose completion records no panel digest, and a B
  with neither a recorded digest nor an attestation.

A drop is tested the same way, as `splice(R, drop D)` against the release built from the kept
Analyses. The permitted differences are:

- 2 and 4, against the rebuild;
- 5, where kept rows keep `R`'s evidence;
- 6, as names a dropped Analysis made ambiguous;
- 7 and 8.

The fixtures add a reversed indel observed only by D, which changes a kept row's Clumps in
both releases.

**Covered only by the real-data run** *(#522)*: the Trial Store reaches a union
`residual_range` other than `R_B`'s (2.0 against 0.5) and difference 9 under one `se` plan,
but not a union `se` plan other than `R_B`'s (compared by the same rule and recorded), Rho
products that block differently, difference 5's gate cases, or the opposite-allele-order
pair (from #522's real-data round 1 it reaches a Dense reference row only I observes with
an EAF, at one of §7's one-sided rows); the equivalence module names each, and its real-data
mode compares the owner's run exhaustively and records which it reached
(`SPLICE_EQUIVALENCE_REACH`). Difference 4's real-data bound is ruled, 0 (bitwise), from
that run's measurement, and the module holds real data to it as it holds the Trial.

**An imputed cell one release fills and the other does not** *(#522 fix rounds 5 and 6)*.
Two filters decide whether a candidate fill is kept. `admissible(z, se)`
(`admission/cells.py`) asks only that `z` be finite and the SE finite and positive. Both
releases read the same observed `z` (its plan and codes are pinned equal), so the
elastic-net fit, `min_cor` and the region cap, which depend on `z` alone, are the same in
both, and a bounded factor moves a finite positive SE to neither overflow nor underflow:
`admissible` never differs. The second filter is `storable`
(`completion/fill_shards.py`, `_without_se_out_of_range`), which leaves out a fill whose SE
is above 65,504 (`SE_FLOAT16_MAX`) and counts it in `completion.se_out_of_range.imputed`.
An imputed SE is `median(se·√het)/√het_ref`, which can exceed every one of its inputs, so
where it lies within both releases' bounds of 65,504 one release can keep the fill and the
other leave it out. The manifest records a count per Analysis and `completion_quality`
combines out-of-range fills with other missing cells. Neither identifies the omitted
cell. A recorded count may also include a fill left out at a row where completion later
folded an observation. The comparison therefore reports each one-sided fill in the
Dense Component, Indexed Variant Subsets, Top-Hit tiers and answers. A cutoff exemption
would require a record that identifies the omitted cell *(#522 fix round 12)*.

**`se` on an imputed cell** *(#522 fix rounds 4 and 5)*. An imputed SE is not coded from a
source value but computed, per LD block, from its Analysis's observed SEs there:
`se_ref = median_i(se_i·√het_i) / √het_ref` (`completion/impute.py`, `scalar_n_se`), with
`het` the panel's, the same in both releases, and the same membership. Each release
computes it from its own observed SEs as completion reads them, through the decoder, as
`float32`: the union's each within its observed build's half step `h_U` plus half that
`float32`'s spacing; the Increment's each its `float16`, as its completion reads it from
its plane (its `se_exact` is carried, not read, by the imputation), within half a `float16`
spacing at the value, subnormals included. If every input moves by a factor within
`exp(±b)`, every product `se_i·√het_i` moves by the same factor, and the median, being
monotone in each input, moves within it too: **a median moves no further in log than its
inputs**, and dividing by the same `√het_ref` adds nothing. So a release's imputed SE is
within `b`, the largest of its inputs' own bounds, of the value the exact inputs give, and
then within its own coding bound of what it stores. On an imputed cell, difference 9's
allowance therefore adds each release's `b`, taken input by input at each input's own
value, never as a constant. A kept Analysis's imputed cell gets it only in a block where
its observed SEs, observed and finite in both releases, differ bit for bit; where they are
equal both releases computed the same median from the same inputs, and only the coding
differs. Each block is judged from its own input rows, and an imputed cell takes the bound
of the block that imputed it: a boundary variant two blocks share belongs to the block that
starts there (ruling, 5 Nov 2026), so a neighbour's differing inputs never widen a block
whose own agree *(#522 fix round 6)*.

**SEs above `float16`'s range** *(#522 fix rounds 5 and 6)*. An observed SE above 65,504
is left out and counted (`n_missing_se_out_of_range`) by `storable`
(`encoding/association_codec.py`), which every encoder's caller runs before any plan is
applied, under `float16` and `int8_residual` alike (spec §15, #338;
`tests/test_dense_vcf_build.py`, `test_an_se_above_float16s_range_is_left_out_counted_and_not_failed_by_fidelity`).
So the union, whatever its plan, holds no observed cell that the Increment leaves out, and
an imputed median loses the same inputs in both. Fills are judged by the same rule after
imputation, with any one-sided fill reported as above.

**`eaf` in the comparison** *(#522)*. A coded cell is compared as a float64 logit,
`logit(baseline) + code·step`, with half its release's step. An exact exception compares
equal: both builds hold the same source value as the same `float32`. One widening: a
**crossover** cell, whose value completion took from a coded Overflow cell of the
observed build (that build names it), carries its release's half step as well, and the
`float32` rounding of the value it was decoded to, at that value: completion holds the
decoded frequency, `expit(logit(b) + code·step)` rounded to `float32`, as the exception
*(#522, real-data round 1: 368 Dense cells and the two subset cells they hold were past
the half step alone, by 2e-8 to 5.7e-6 in logit, each crossover exception against its
exact twin and each within that rounding, the largest at 0.967 of it)*. An exact
Increment cell carried into the splice gets no widening.

**Real data** *(owner, 29 Nov)*. The same three steps on a small real Hybrid built under
today's rules: B about 20 Analyses with local harmonised hg38 sources, I about 5 others (one
with Overflow-only variants, one case-control), splice I into R_B, and build and complete
B ∪ I from scratch; compared as above. The owner launches it from a dedicated worktree.

**(b) The splice proof, run by every splice before it publishes,** in the place
`_require_same_answers` holds in `rewrite_release`. It has three parts.

1. **The cell proof, exhaustive.**
   - Every kept Analysis decodes to the same values in every plane, cell for cell, under
     `A` and the identity Dense map. The same holds for its Overflow segment under `S`.
   - Every added Analysis decodes to the Increment's values: `z` and `imputed` exactly,
     `eaf` within half the release's step of the Increment's exact `float32`, and `se`
     exactly, or, into an `int8_residual` release, within half its `se` step in log (§5,
     ruling 10).
   - Every kept Rho pair's `float16` and `n_null` bytes equal SOURCE's, under `A`.
   - Every pair involving an added Analysis is recomputed from the spliced planes by `rho.py`'s
     estimator and must equal the stored bytes. Such a pair crosses the two releases, so no
     Increment answer exists to compare it with.

   It is a banded read of both grids and both CSRs, plus a second estimate of the new pairs.

   *21 Dec 2026 (#599):* the Dense part is one banded pass over SOURCE's, the Increment's
   and the spliced grids, on the splice's forked workers (`store.banded_pass`, the
   builders' pool, ADR 0056). A band reads each chunk of each plane of each release once,
   and every comparison takes it from there: the kept planes, the added planes, the mask
   and the kept `n` grid columns. Each grid's EAF exception table is streamed once, in row
   order, by the parent (validation's `TablePages`), and each band is handed its run of
   it; the decode looks each excepted cell up once in that run, and the added check takes
   the values the decode resolved, never looking a key up again (a staged OGS-00011 band
   had resolved its 1,750 keys twice, kept columns included). A difference is still named
   by the first cell of each plane in each stored shard of rows. The Overflow part reads
   windows of whole inner chunks of the spliced rows on the same pool. A long Analysis is
   split across windows, and a window may hold kept rows and added ones both, so no
   spliced chunk is read by two. A window reads the SOURCE and Increment rows it compares
   as runs: each Analysis's rows one, those sharing a chunk one. It never reads a chunk
   that only a dropped Analysis's segment holds, and a window that would decode more than
   4,000,000 input rows is halved (one OGS-00011 window had decoded 65.0M SOURCE rows
   across dropped Analyses). A chunk of SOURCE or the Increment that two windows read is
   read once, by the parent, before the workers fork, and inherited. Measured on OGS-00011
   at 32 workers (22 Dec 2026, counted per chunk; 245 windows):
   - the spliced release's 4,408 chunks of each plane, each once (before: the chunk at the
     first added row twice);
   - the Increment's 970, each once (before: 1,019 reads, 1.0507 times its stored
     `variant_index`);
   - SOURCE's 3,480 chunks that its kept segments touch, each once: 0.7957 times its
     stored `variant_index` (before: all 4,408, 1.0391 times).

   The Overflow proof took 37.7 s, against 47.4 s for the code before run back to back
   on the same host. The Dense proof took 12 min 37 s to 15 min 37 s by host load
   (21 Dec). The per-variant `eaf_baseline` is read once by the parent and
   inherited, the exception tables are streamed as the Dense one is, and the exact-`eaf`
   check of the added rows runs in the windows that read them. Differences are gathered
   per Analysis and named as before, in the same order. An error a band or a walk raises
   in a worker reaches the parent as raised: its type, message and attributes (ogquery's
   `InvalidAssociations` names the variant and Analysis), noted with the band or walk. The answer proof asks each
   question set (SOURCE's; for an add, the Increment's too) of its two releases in
   lockstep (`ogquery.digests.projected_answers`): each pair of answers is compared and let
   go of before the next is asked, so a walk holds one answer of each release, never its
   whole answer set (on OGS-00011 that was ~78 GB walking and 150 GB handing the answers
   back, so the walks went one at a time). Each set runs in its own forked worker, building
   its question set there, both sets at once where memory holds them; a set's two walks
   run at once, each on its own thread, one answer made ahead of the judge that takes
   them in lockstep (three of a walk held at most), and each walk's banded reads run on
   the set's share of `--n-workers`. The answer proof begins as the axis is held, beside
   the cell proof, where a quarter of `MemAvailable` holds as many sets at once there as
   after the cells; otherwise after them (#599 round 7). `validate` runs beside the walks
   once the cells are proved, as soon as no more question sets walk than the same budget
   holds beside it (its tree peaked at 49.8 GiB on OGS-00011; 56 GiB is kept), where it
   followed the proof (#599): on OGS-00011 it begins as SOURCE's set ends and is done 9
   min before the Increment's. Each fails the run by its own error, a failure of both
   names the two, and a worker lost in either is noted with which. ρ, the largest
   allowance, is read from the largest frequency below 1 where one is above 0.5 and none is
   subnormal, bit for bit the whole array's (`largest_exact_eaf_allowance`). Only
   the counts and differences come back. The caller's heap and each question set are
   frozen out of Python's cyclic collector while the walks run (`gc.freeze`): a walk
   allocates a container per variant, and the collections that triggers traversed the
   write's whole heap (OGS-00011: 59k variants a second, over 90% of it collecting,
   against 1.1M a second alone). The added Analyses' `eaf` bound, δ plus ρ, needs
   every answer's rounding (ρ): each pair is judged within δ plus its own ρ, which is no
   wider, and only a pair whose `eaf` differs there keeps its two `eaf` arrays, to be
   judged again within the whole ρ; one pass. A release is asked through its own Indexed
   Variant Subsets, which the Increment does not carry: those answers come alone and are
   not the Increment's (§8b). Where the Increment keeps no per-variant N and the spliced
   release does, each added Analysis's spliced `n` is proved to be its `sample_size`
   (`analysis_level`) and set aside, as SOURCE's is where every N is dropped. SOURCE
   completed before #587 is asked at the reference N its completion applied, as the
   splice fills it (`stated_reference_ns`, ogquery's `reference_ns`), every column
   compared: ogquery refuses a stated N the release contradicts, and the refusal is the
   proof's failure. The `--n-workers` default is every usable CPU.
2. **The answer proof, by projection.** Questions are posed by `analysis_id` and ALID, never
   by index. Each answer is projected before anything is compared:
   - **Projection happens before any truncation.** A question with a limit, such as a global
     `top_hits` (`digests.py:352–363`), is posed without the limit. It is projected to the ids
     being compared, and the limit is then applied to both sides. A limited answer is never
     filtered after truncation (`facade.py:983`), because filtering cannot recover a hit that
     an added Analysis displaced.
   - **Numbers are compared before hashing**, as decoded arrays: exactly for a kept Analysis,
     and for an added or replaced one against the Increment, with `eaf` within the step and,
     into an `int8_residual` release, `se` and `beta` within the `se` bound (§5). A
     digest is taken only of what has already been compared.
   - **Names are compared separately from numbers.** A kept variant's rsID and `source_alid`
     must equal SOURCE's, except at the variants splice listed (§7). Each listed variant
     must be in the state §7 gives, and the list must be exactly the set of differences.
   - **Indices are projected through the maps.** `analysis_index` → `analysis_id` and
     `variant_index` → ALID in each release's own terms. A PheWAS or range answer is compared
     row by row on `(ALID, analysis_id)`. SOURCE's rows for kept Analyses must equal the
     spliced release's. The spliced rows for added and replaced Analyses must equal the
     Increment's answer to the same question. A Rho answer among kept ids must equal SOURCE's,
     bitwise.
   - **Explicit probes for every added, replaced and dropped id.**
     - An added id answers as the Increment does.
     - A replaced id answers as the Increment does, never as SOURCE did.
     - Only a dropped-only id is refused with `UnknownAnalysisError`, and never answered empty.
   - **Pruned variants are checked in bulk.** Every pruned ALID is looked up in the spliced
     ALID sidecar and must be absent, in one vectorised lookup. It must never be found as a
     present variant with no associations. Every off-panel variant splice added is already
     covered cell by cell (part 1). A deterministic spread of 20 of them, and 20 pruned ones,
     is also asked as PheWAS questions.
   - **Clumps are not compared with SOURCE's.** They are re-clumped (§4), and a kept row can
     legitimately change. `validate`'s `clumps.*` rules judge them, as after any build's clump
     step.

   The question set is SOURCE's own spread from `ogquery.digests`, plus every added, replaced
   and dropped id and the variant probes above.
3. **`validate`, in full.**

Any difference discards the staging directory and leaves SOURCE untouched.

**ogquery's digests cannot simply be made mapping-aware, but its question set can.** A digest
of an array that holds indices cannot be translated after the fact. The questions can be posed
by key, without limits, and the answers projected before digesting. `digests.py` is ogquery's
single owner of the question set (its docstring), so this belongs there: `release_answers`
gains the reference release's identifiers and a projection. With the `release_id` guard (§2),
that is one ogquery minor release, tracked under #521.

**(c) Removal on real data** *(owner, review)*. OGS-00011's first increment drops nothing, so
it proves only the add. Removal is proven on real data by a **staged, never-published drop**
of a few of OGS-00011's Analyses:

1. `splice-release --drop` into a scratch destination;
2. the proof of (b), with `validate`;
3. the destination is discarded.

The Analyses chosen should include index 0 (the worst case: every shard column rewritten), the
last index, and an Analysis with Overflow associations no other Analysis observes, so that the
axis is pruned. #521 carries it out and records its timings, which replace §10's drop-only
estimates.

### 9. Lineage and records *(owner: ruling 2; ruling: F1; the field: this ADR)*

Every splice appends one entry to `provenance.lineage` (spec §2b) in both manifests. The
first splice of a release starts the list. An entry records:

- `source_release_id`, and the `increment_release_id` (or `null` for a drop-only splice);
- `source_fingerprint`: the content fingerprint of SOURCE as splice read it (below);
- `added` and `dropped`, as `analysis_id` lists;
- `n_analyses_before` and `n_analyses_after`;
- `source_record`, or `null`: an object of key → value pairs, each an attested fact splice
  used (§3), with who accepted the attestation. The keys are:
  - `rsid_conflict_policy`;
  - `source_assembly`;
  - `variant_reference_sha256`;
  - `reference_panel_sha256` (`null` when the build took none);
  - `ld_panel_digest`;
  - `indexed_subsets` (name → `variant_list_path` and `overflow_only`);
  - `attested_by`;
  - `evidence` (the registry records each value was read from).
- `reason`, `at`, `tool` (`opengwasdb splice-release`), `opengwasdb_version` and
  `opengwasdb_git_hash`.

The field lives in `provenance`, not at the top level. ogquery's `StoreManifest` drops
top-level keys it does not know when it writes a manifest back (`ogquery/manifest.py:116`
`from_dict`, `:143` `to_dict`). Completion writes manifests that way
(`layouts/hybrid/complete.py:485, 973`), so a top-level `lineage` could be lost silently,
whereas `provenance` is carried as an opaque dict by every writer. A new rule,
`manifest.lineage` (#521), holds the last entry to the release:

- `n_analyses_after` must equal `analyses.tsv`'s row count, and
  `n_analyses_before − |dropped| + |added|`;
- every added id must be in `analyses.tsv`, and no dropped id that was not re-added.

**Concurrency: the parent is checked at publication, by content as well as by `release_id`.**
`lineage[-1]` names the release this splice read, in two ways:

- by `source_release_id`;
- by `source_fingerprint`, a digest of SOURCE's content.

The `release_id` alone does not identify the parent. stores ADR 0044's in-place post
additions change a published Store and keep its `release_id`: OGS-00011's Rho and Clumps were
added in place under `1459d7e2-48de-486a-ad7a-e6dc8d26f935`. A splice that read the Store
before such an addition would otherwise pass a `release_id` check against the Store after it.

**`source_fingerprint`** is `{"algorithm": "opengwasdb-release-fingerprint-v1", "sha256": …,
"n_files": …}`. It is computed by one new owner, `opengwasdb.store.fingerprint.release_fingerprint`
(#521), and taken at the start of the splice, before anything is read. The `sha256` covers
both of these:

1. **A sorted listing of every regular file under the release**, with its relative path and
   its byte size. This includes the nested Dense Component, so any file added, removed or
   resized is seen.
2. **The sha256 of the content of every metadata file.** That is both `manifest.json`,
   `analyses.tsv`, every `zarr.json` under both `data.zarr` trees, and `dense/index.sqlite`.

**Every ADR 0044 addition changes one of these.** Rho, Clumps and an Indexed Variant Subset
each add groups and `zarr.json` files. Clumps also change the manifest's `clumps` entry and
`analyses.tsv`, and a recount changes `analyses.tsv`.

**What it does not see:** a rewrite that keeps every file's path and size and touches no
metadata file, such as a shard rewritten in place at the same size. The registry's check that
the published directory is unchanged since the splice started (stores ADR 0045 §6) covers that
case.

It is cheap and deterministic. OGS-00011 has 30,116 files, and its metadata files total
364 MB, of which `dense/index.sqlite` is 359 MB (measured, 28 Nov 2026). It does not hash
the planes: that is `ogquery.digests.release_digests`, the proof's whole-answer digest,
which costs about 35 min (§10).

- **The engine's half:**
  - `lineage[-1]` carries both fields, which `--plan` and the splice's report also print;
  - `opengwasdb info --format json --fingerprint` prints the live release's fingerprint, so
    the registry can compute it without importing the engine (stores ADR 0023). This is #521.
- **The registry's half** (stores#546, stores ADR 0045 §6): publication refuses unless the
  live release's `release_id` equals `source_release_id`, **and** its fingerprint equals
  `source_fingerprint`. Another splice, a rebuild or an in-place addition published in
  between fails one of the two, and the operator re-runs the splice against the new live
  release.

ADR 0043's lock serialises the commit of a staging directory, not the choice of parent, so it
cannot prevent a stale-parent publication on its own.

**Lineage leaves the stamp to the release's features**
*(ruling, F1: the orchestrator, 28 Nov 2026, in the orchestration of #508)*. Before the
amendment, §21.1 classed "a new `provenance` block" as a compatible change that moves the
remainder, which would have made a spliced release 0.3.1. The ruling keeps 0.3.0 instead, on
this evidence:

- **No 0.3.0 package misreads `lineage`.** This is ADR 0106 §9's test. The field is opaque
  `provenance`, no rule of such a package judges it, and its completion refuses a completed
  source anyway.
- **Moving would fail releases for metadata no reader interprets.** Every package before
  #521 would fail a spliced OGS-00011 on `clumps.declared`, because Clumps are allowed only on
  0.3.0 (`opengwasdb/clumps.py:84` `CLUMPS_FORMAT_VERSIONS`,
  `validation/rules/clumps.py:204`). The same packages would refuse to clump it
  (`clumps.py:219`), to build its `by_variant` (`layouts/ragged/by_variant.py:698`) and to
  complete it (`store/open.py:247`). A query reader would only warn: ogquery 0.5.0 reads a
  0.3.1 release with a warning (`ogquery/format.py:337` `check_format_version`).
- **Precedent.** `provenance.converted_from` (#492, ADR 0105) is a provenance block added at
  0.3.0 with no move, and until now with no rule in §21.1 to say why.

So §21.1 now names a class, *a record of how a release was made*: a `provenance` block that no
reader needs to decode an array or answer a query, and that only says how the release came to
be. Such a block is compatible and moves nothing. `converted_from` and `lineage` are its two
instances. **The writing package's own `validate` may judge the block.** `converted_from`
lowers the rules it names to warnings and has its own rule
(`validation/rules/release.py:545–552`). So an older package's `validate` can be stricter on
such a release, never laxer. A block that a reader must interpret still moves the remainder.
§21.0 says explicitly that it is a different rule: §21.0 edits values already in published
Stores, while this class appears only in releases written from then on.

**A Hybrid collision record moves the root to 0.3.1** *(owner, 30 Nov 2026)*. Its
entry declares separate files beside the shared Variant Table (§7, spec §2c). Readers
of 0.3.0 can still use every existing array and name. An older validator sees the
newer stamp and can identify the additional files as outside its known envelope.
Build and Reference Completion select the minimum stamp per manifest. Splice applies
the same rule. An add writes a record, a drop from a recorded source retains the
record for kept rows, and a drop from a legacy source has no record. The Dense
Component keeps 0.3.0 and reads the Hybrid's shared axis through its map.

**The Validation Record and `build_elapsed_s` are the registry's** (stores ADR 0004, amended
by stores#546). The engine's position, for that ADR:

- **The published release's `build_elapsed_s`** is the sum of the steps that produced it: the
  Increment's build and completion, the Increment's Observed-View Check, and the splice. It
  is not cumulative. The lineage links to the previous release's records, so the cumulative
  cost can be derived and is never double-counted.
- **`validate` runs once.** The splice's staged `validate` (§1) is the release's. The
  registry records its result rather than running it a second time.
- **The Observed-View Check runs on the Increment's observed → completed pair only.** The
  splice proof's cell proof already covers the kept Analyses exhaustively, where the check
  samples.

### 10. Cost model: OGS-00011's first increment, and an early drop *(this ADR)*

**M** is a measurement, with its record. **E** is a projection, with its basis. Every splice
row is **E**, since no splice has run. Times are in minutes.

- The first increment adds 89 Analyses and drops none.
- The drop column is a drop-only splice (an erratum) at OGS-00011's size, with the dropped
  Analysis at index 0, the worst case for the Dense planes.

| Step | First increment | Early drop | Basis |
|---|---|---|---|
| **Rebuild today**: build + completion | 2,442 (40.7 h) | the same | **M** `build.json` 71,851 s + `complete.json` 74,651 s |
| Rebuild, every recorded step | 2,811 (46.9 h) | the same | **M** sum of `records/*.json` (Context) |
| Increment build, 89 Analyses | 60–90 | — | **E** from **M** small builds that run the same phases: OGS-00032, 369 Analyses, 4,696 s; OGS-00033, 193 Analyses, 6,342 s (`records/build.json`). Fixed costs dominate: Pass 1 merge 16 m 52 s and 17 m 14 s |
| Increment completion | 60–120 | — | **E** from **M** OGS-00032, 5,846 s, and OGS-00033, 7,170 s, whose LD-block phase was flat in Analyses (51 m 12 s for 369, 52 m 52 s for 193). OGS-00011's own LD-block phase scales to 14 min for 89 (8 h 30 m × 89/3,245) |
| Increment Observed-View Check | 5–30 | — | **E** from **M** 12,129 s for OGS-00011's 3,245 (`completion-observed-view-check.json`): × 89/3,245 = 5.5 min, with fixed costs allowed for |
| Splice: Dense planes | 5–10 | 45–60 | **E**. An add changes only the last shard column, 262 of 3,334 columns (7.9%) of every row shard. A drop at index 0 rewrites every shard column. Basis: completion's whole-grid `Band write: done in 43m30s` (**M**, `complete.json`), which writes every plane from decoded values, where splice moves codes |
| Splice: exception re-key, Overflow segment surgery and axis remap, baselines, shared sidecars, `by_variant` | 60–90 | 60–90 | **E** from **M** completion's shared-table and Overflow phase (56 m 36 s, stderr 15:07:21 → 16:03:57) plus `by_variant` (13 m 29 s), at the same 1.71e9 Overflow associations. Requires §2's integer maps, not `_remap_shared_axis` |
| Splice: tiers rebuilt | 15 | 15 | **E** from **M** OGS-00011's completion: Dense scan and write 5 m 42 s at 24 workers, Overflow scan 7 m 26 s |
| Splice: Clumps, every Analysis | 10 | 10 | **E** from **M** 591 s for 3,245 (`completion-clump.json`), × 3,334/3,245 |
| Splice: Rho | 5–36 | 1–5 | **E** from **M** 2,145 s for all 5,263,390 pairs (`completion-rho.json`). The add's 292,721 new pairs of 5,556,111 are 5.6% of that work, about 2 min. Its read of every kept column at the thinned rows is part of what the full run does, so the full run bounds it from above. A drop only re-packs bytes |
| Splice: `completion_quality`, `analyses.tsv`, manifests | 2–5 | 2–5 | **E** row edits and a recount (`completion-recount-top-hits.json`, 2.6 s, **M**) |
| Splice: Indexed Variant Subset `hm3`, rebuilt | 20–23 | 20–23 | **E** from **M** 1,152 s and 1,372 s (`indexed-subset-hm3.json`, `completion-indexed-subset-hm3.json`) |
| Proof: SOURCE's spread, both releases | 73 | 73 | **E** from **M** rewrite-release's 190 questions: 2,104 s on the source and 2,258 s on the staged copy, an average of 11–12 s a question |
| Proof: added and replaced ids, both sides | 15–33 | — | **E** 89 ids × 2 releases × 5–11 s a question, from the same **M** average |
| Proof: ALID probes | 7–15 | 4–8 | **E** 40 PheWAS probes (20 added and 20 pruned; a drop has only its 20 pruned ones) × 2 releases × 5–11 s, from the same **M** average, plus one vectorised lookup of every pruned ALID. A dropped-only id's refusal costs a lookup |
| Proof: cells | 60 | 60 | **E** two banded reads of both grids, at the band-write rate above |
| Proof: new Rho pairs recomputed | 5–36 | — | **E** as the Rho row |
| `validate`, once | 38–41 | 38–41 | **E** from **M** 2,308 s and 2,459 s (`completion-validate.json`, `validate.json`) |
| **Total** | **440–687 (7.3–11.4 h)** | **328–390 (5.5–6.5 h)** | **E**, the rows above summed |

The first increment is **about 3.5–5.5× cheaper** than the rebuild's 40.7 h, and **4.1–6.4×
cheaper** than its 46.9 h of recorded steps. The floor is whole-release passes, not the 89
Analyses. These passes are the Overflow remap, the tiers, the subset, SOURCE's spread, the
cell proof and `validate`. They take 266–302 min (4.4–5.0 h) in either column, which is most of
the splice's own 315–447 min (5.3–7.5 h) for the increment, Increment steps excluded.
OGS-00032 and OGS-00033 are an order of magnitude smaller: 369 and 193 Analyses, with
278,775,501 and 327,434,261 Overflow associations (**M**, their `records/complete.json`). Every
**E** is to be replaced by a measurement when #521 (with §8c's rehearsal) and #522 run.
Benchmark numbers are re-run, never hand-edited.

**Measured, replacing the drop column above** *(#522, 29 Nov 2026, as (c) asks)*. §8c's
second rehearsal dropped GCST000998 (index 0), GCST91006210 (the last) and GCST90104345
(Overflow-only variants) from OGS-00011 at `d21842ec`, `--n-workers 24`, host load 65–90:
3,245 → 3,242 Analyses, 47,920,732 → 47,873,898 variants (46,834 pruned). **M**,
`notes/rehearsal-2-result.md` in the orchestration of #508 (the run's `stderr.log`):

| Phase | Seconds | Minutes |
|---|---|---|
| copy | 0.3 | 0 |
| Dense planes (every shard column, index 0 dropped) | 4,182 | 70 |
| Overflow segments and tables | 447 | 7 |
| shared axis and sidecars | 653 | 11 |
| `by_variant` | 758 | 13 |
| Rho (re-packed bytes) | 0.4 | 0 |
| `completion_quality`, `analyses.tsv`, manifests | 30 | 0.5 |
| tiers | 868 | 14 |
| recount | 0.5 | 0 |
| Clumps | 379 | 6 |
| Indexed Variant Subset `hm3` | 1,738 | 29 |
| overview | 0.8 | 0 |
| **splice** | **9,057** | **151** |
| proof (single-threaded: the Dense cell proof about 3 h, the Overflow proof about 55 min at about 60 Analyses a minute, then the answer proof; 202 questions, 0 differences) | 14,889 | 248 |
| `validate` | 2,179 | 36 |
| the rest of the wall time, by difference: the preflight, the fingerprint and the report | 554 | 9 |
| **total, wall (7:24:39)** | **26,679** | **445 (7.4 h)** |

Peak RSS 143.5 GB (the exception tables held whole, §13). The proof's single thread is a
recorded follow-up, not this ADR's. The estimate's splice phases were close (Dense 45–60
min estimated against 70 measured; the axis, `by_variant` and Overflow 60–90 against 31);
the proof was not (about 2.3 h estimated against 4.1 h measured).

**An add, estimated** *(#522; **E**, to be replaced by the measured run)*: the owner's
real-data §8a run (§8a) on a small Hybrid of 20 + 5 Analyses from OGS-00011's sources:
each build 40–60 min and each completion 55–75 min (**M** OGS-00032 and OGS-00033's
fixed-cost phases, `records/{build,complete}.json`), the post steps 10–25 min, and the
splice with its proof and `validate` 30–50 min on a 25-Analysis release, with B ∪ I's own
build and completion run beside the B → I chain: **4–6 h wall, 6–9 h of compute.** An
OGS-00011-sized add is no longer planned (owner, 29 Nov).

### 11. Format 0.4.0 (#517) *(owner: ruling 1; the split: this ADR)*

**Survives, written format-agnostic:**

- the index maps (§2);
- column surgery on any plane, through its declared Store Encoding, never a hard-coded dtype;
- exception re-keying, CSR segment surgery, the tier and Clumps rebuilds, Rho and
  `completion_quality` surgery;
- the name merge, as a rule over ALIDs and the sidecars;
- `provenance.lineage` and the rule `manifest.lineage`;
- all three proofs.

Splice orders the axis only through `variants.axis.sorted_alids`, never a copy. #517 changes
that owner's tie order (A1, A2 → REF, ALT), and splice follows it without change.

**Reworked at 0.4.0:**

- everything `--increment-of` pins at build time (#522): ALID formation, orientation and
  `allele_not_reference` all go through #517's single owner in `opengwasdb.variants`;
- the pin table (§3), which gains the reference sequence digest ADR 0108 §7 puts in the
  manifest;
- splice's version gate.

A 0.3.0 or 0.3.1 release can take a 0.3.1 Increment pinned to its identity and build
rules. The collision record adds no allele-identity or signing change. A 0.4.0
Increment is refused by name by a 0.3-series release, and a 0.3-series Increment by a
0.4.0 one, because the two sign statistics for different alleles (#517).
OGS-00011's increment is superseded when the Store is rebuilt at 0.4.0 (ruling 1).

**Implemented at 0.4.0** (#508, reconciled with the released CPRA writer and ogquery 0.10,
1 Dec 2026). A Reference-Completed 0.4.0 Hybrid takes `--drop` and `--add` of a native
0.4.0 Increment and stays 0.4.0. The rework above lands as follows:

- *Pins.* The CPRA source record and `SourcePins` hold the Increment to SOURCE's
  `cpra_normal_form` (the same Byte Genome sequence digest), its recorded Byte Genome
  SHA-256, the projected identity of its derived dbSNP table and the files it consumed,
  its Admission rules and the completion's LD panel digest (`increment.source_pins`,
  `cpra_dbsnp_identity`). A changed Variant Reference, dbSNP file, SOURCE fingerprint or
  LD panel is refused before anything is written. Build, completion, the splice and
  `--prove-only` each reopen the verified `--byte-genome` and `--dbsnp`.
- *Names.* §7's name merge and the collision record are 0.3-series only. A 0.4.0
  splice writes the merged CPRA axis through the released Variant Axis writer, which
  names it by joining the pinned dbSNP table on each CPRA and rebuilds the rsID and alias
  indexes (ADR 0110); the proof checks the names and aliases against that table.
- *Admission.* A 0.4.0 Hybrid carries its Admission rejection counts per Analysis
  (`admission-counts.json`, spec §2). The splice keeps the kept Analyses' rows, appends
  the Increment's, and holds both manifests' totals to the file; a partial removal from
  a release without the file is refused.
- *Proofs.* §8's cell, answer and validation proofs run unchanged on the CPRA axis, with
  Clumps rebuilt against the CPRA LD Stores (`require_ld_joinable`, ADR 0108 §9).

### 12. What the engine gives the registry *(this ADR, for stores#546)*

1. **`build-hybrid … --increment-of SOURCE`** (#522).
   - Inputs: the added Analyses' manifest rows, SOURCE, and the `--source-record` attestation
     for what SOURCE lacks.
   - Output: an Observed-Only Increment and its Admission Record, beside it as for any build.
     It records `provenance.build_inputs` (as every build does from #522: the digests of the
     Variant Reference and reference panel it read, each row's effective assembly, its rsID
     policy, its build rules, and the count of disputed keys with every variant they reach)
     and `provenance.increment_of`. Every build-time pin it does not share with SOURCE is
     refused before a source is read.
   - Each of the 89 passes or is refused at resolution, with its evidence in the registry's
     `ancestry.tsv`. The candidate workflow writes it (`opengwasdb-stores`
     `manifest_generation/candidate_workflow.py`), as for any build (ruling 6).
2. **`complete-hybrid INCREMENT DEST --ld-panel … --ancestry …`**, with SOURCE's panel and
   ancestry. It records `ld_panel_digest` (#327). Its impute set is the same rule over its
   own rows; splice refuses an Increment whose fallback (§3) differs from SOURCE's or the
   final membership's, which is the one case where that rule would differ from the
   final membership's.
3. **`splice-release SOURCE DESTINATION [--add INCREMENT] [--drop …] [--source-record FILE]
   [--ld-store …] [--ld-store-y …] [--ld-store-mt …] [--indexed-subset …] [--reason …]`**. Run it with `--plan` first. It prints
   one JSON object:
   - `source_release_id`, `release_id`, `increment_release_id`;
   - `added`, `replaced` and `dropped` ids, `n_analyses_before` and `n_analyses_after`;
   - `n_variants_before` and `n_variants_after`, and the off-panel variants added and removed;
   - every rsID and `source_alid` change, by variant, and the SOURCE blanks §7 kept;
   - each added Analysis's `eaf` exception share and EAF-orientation verdict;
   - the proof's question counts;
   - `source_fingerprint` (§9);
   - **the `validate` verdict** of the staged release, as `validate --format json` gives it
     (status, checks, warnings, errors), run with all the splice's clumping reference maps.
     Proof-only validation uses the same maps. The
     registry records it as the release's validation and runs no second `validate` (§9).
     This is #521;
   - **the post-step counts** of the new release: `n_associations`, `n_top_hits`, and, where
     it has Clumps, `n_loci_5e8` and `n_unclumped_5e8`. This is #521;
   - `elapsed_s` and the phase timings.
4. **`--source-record`**: the attestation the registry writes from its step records, for a
   SOURCE that predates recording these facts, and that the owner accepts. It holds the keys of
   §9's `source_record`. For OGS-00011 they come from `records/build.json`,
   `work/analyses.tsv`, `records/complete.json`, `records/completion-indexed-subset-hm3.json`
   and `validation.yaml`. It may also attest `build_rules` (§3). Without it, the add refuses
   any SOURCE that recorded no digest. (OGS-00011 0.3.0 is not spliced at all, 29 Nov.)
   The requirement is the add's: a drop builds nothing against SOURCE's Variant Reference,
   reference panel or LD panel. It checks the clumping reference maps and `--indexed-subset`
   pins against SOURCE's records without requiring an attestation. A drop uses none of a `--source-record` it
   is handed, and its lineage entry's `source_record` is `null`: lineage records only the
   attestations a splice used (§9). *(Qualified by #521's review, round 1.)*
5. **`info --format json` prints `provenance` and `n_analyses`** (#521). Today it prints
   neither (`cli/main.py:479`), and stores ADR 0023 lets the registry read a Store only
   through `info`. With `--fingerprint` it also prints the release's fingerprint (§9). The
   registry then reads these through `info`:
   - `release_id` and `created_at`;
   - `provenance.lineage[]`, whose last entry carries `source_release_id` and
     `source_fingerprint`;
   - `n_analyses`.

   It checks ruling 6's GCST90132314 by name against `added` and `analyses.tsv`. It refuses
   publication unless the live release matches both `source_release_id` and
   `source_fingerprint` (§9).
6. **A command that prints an LD panel's digest** (#522, after #327 is on main). `opengwasdb
   ld-panel-digest PATH --ancestry ANCESTRY` prints the digest that #327's completion records
   as `provenance.completion.ld_panel_digest`, from the same function, so the two always
   agree. The registry puts it in `--source-record` as `ld_panel_digest` (§3). That is an
   attestation that the panel at the recorded path is the one completion read, which the
   owner accepts. The command never makes it a build-time record. *Amended by
   [ADR 0114](0114-cpra-native-completion-panels.md) §2:* the function is the panel gate, so a
   CPRA-native panel's digest is printed only given `--byte-genome`, on the genome it was made on.

### 13. What #521's drop settles in code *(#521)*

The drop direction is built (`opengwasdb/layouts/hybrid/splice.py`). Where the decisions
above left a choice to the code:

- **A drop's `shared_map` is the rank of a keep mask**, with no ALID search: a drop's new
  axis is a subset of SOURCE's, in SOURCE's order. `AlidIndex` (§2) is the add's, where
  two axes are merged. The pruned rows are the Overflow rows a dropped Analysis's segment
  holds, less the Dense rows, less every row whose `by_variant` entry names a kept
  Analysis. *(#599)* The plan finds both sets from `variant_index` itself, the rows kept
  segments hold and the rows dropped ones hold, read once in windows of whole chunks
  across the run's workers, not row by row from `by_variant`, which holds the same
  associations by row: on OGS-00011 that lookup held planning for over 20 min, the
  windows read 881M associations in 4.2 s at 24 workers. The kept rows are the spliced
  `eaf_baseline`'s held rows too, carried on the plan.
- **Column surgery keeps the untouched shards.** Where the plane's recorded layout,
  clipped to the new shape, is the staged copy's, the copy is resized in place and only
  the shard columns from the first moved column on are rewritten; the shards before it
  stay the reflinked source's bytes. Otherwise (a release narrower than one inner chunk
  of Analyses) the plane is written whole.
- **An exact-value table is re-keyed a row band at a time** *(#599; held once, whole,
  before it)*. Its keys are row-major, so each band of the Dense surgery is handed its run
  of SOURCE's table, in order, re-keys it with the band's added entries, and the parent
  appends the band's run to the spliced table's one shard as the bands come back in
  order, writing the shard index and checksum last (`store.streamed_table.StreamedTable`): the
  bytes a whole write makes, with no Store-sized buffer. (Before #599 the re-key held
  OGS-00011's Dense `eaf` table, 1,160,596,577 entries, about 14 GB, in one preallocated
  buffer, and the planes were carried a column shard at a time in one process.) The
  surgery writes every plane of a band, kept and added columns together, on forked
  workers (`splice_dense`), and counts the band's stored cells as it goes, where
  `_stored_associations` decoded the whole staged `z` again.
- **Counts restated in the manifests** come from what the release holds after the
  surgery: `analyses.tsv`'s `completion_n_imputed_total` (`n_imputed`,
  `n_imputed_dense`) and `completion_n_missing_total` (`n_missing_off_panel`), the axis
  and the CSR. A kept Analysis whose count is blank is refused, never counted as 0. A
  per-Analysis provenance list is filtered by `analysis_id`, or by index for
  `se_out_of_range` and `crossover_overwritten`; one of any other length is refused.
  No count is restated from `completion_quality`: since #362 a row is a block's
  *attempts*, a crossover's overwritten ones included, so its sums are not the cells held.
  **`n_missing_imputation_failed` is a delta** (owner's ruling, 28 Nov 2026, #522):
  SOURCE's total, less the on-panel cells each dropped Analysis's own Dense column holds
  missing, plus, for an add, the Increment's total. (Amended 7 Dec 2026, #565: less, too,
  the targets a 0.4.0 completion skipped below the Analysis's observed MAF floor, which are
  missing and no failure; and *not* less its fills left out for their SE, as first
  written: Dense counts such a fill among its failures, so taking it off again restated
  too few.) Kept columns are carried unchanged and a
  pruned variant is off-panel, so the delta is exact whenever SOURCE's total is. A
  dropped Analysis with an *observed* cell left out for its SE is refused: in the planes it
  is indistinguishable from an imputation-failed cell. No `validate` rule recounted this
  total against the planes (#362's exact rules judge `analyses.tsv`'s per-Analysis
  totals), and none was added here; since #565, `completion.failed_total` bounds it on a
  0.4.0 completed Dense component (spec §20.0).
- **Rho is carried only under this package's estimator record.** A matrix whose
  `grid_n` or `method` differs is refused: `write_rho_group` would restamp it. So is one
  whose `overflow_only` record ogquery's `recorded_overflow_only` refuses, missing
  included: the kept Overflow-only Analyses are read through it and renumbered, never
  taken as none.
- **Splice requires SOURCE's exact LD Store, Y Store and MT Store pins.** For each map,
  preflight refuses missing and extra ancestries or mismatched Store identities (ADR 0106
  §4). SOURCE's two components must agree on all three maps' ancestries and Store identities.
  Rebuilding the Clumps and both final and proof-only validation use all three maps.
  Before either validation, splice checks that DESTINATION has Clumps exactly when
  SOURCE does and that their pinned identities agree.
  Preflight also checks that each `--indexed-subset` gives a valid `--overflow-only` policy.
  Before proof, DESTINATION must hold exactly those subsets. Each must record the pinned
  `input_sha256` and a skipped-variant count consistent with its requested policy.
- **`--plan` is `preflight`, the refusals a splice runs before staging**, in full: the
  destination, SOURCE, the drop, the fallback, Rho, the completion counts and the
  post-step inputs. It prints the maps, `shared_map`'s counts and the phases, each with
  the work it will do. A splice's report gives the same phases with their seconds.
  Progress goes to stderr, so stdout is the one JSON object.
- **The cell proof compares `eaf` with or without a physical plane.** A component that
  stores no `eaf` plane still answers an imputed cell with the panel's EAF
  (`eaf_reference`), and that answer must survive the splice.
- **The phase order is `tables`, then `rho`** *(#522)*, for a drop as for an add: an
  add's pairs are estimated from the staged release, read as the release it now is, so
  its manifests are stamped first. A drop's Rho is the same byte re-packing as before, one
  phase later; nothing it writes changes.
- **`rsid_disputes.n_keys` is `null` after any splice that changes membership** *(#522)*,
  a drop included: the variants are the builds' records merged, and keys are not counted
  across builds. Spec §2c documents `null` as unknown; no reader treats it as 0.
- **Splice calls its primitives where they live**, each made importable in place:
  `store.convert.require_valid_staged_release` (taking all clumping reference maps and
  returning the verdict), `store.rewrite.write_completion_quality` and `stamp_manifests`,
  `layouts.ragged.zarr_csr.analyses_spanning`, `layouts.hybrid.complete.scatter_onto_axis`,
  `layouts.dense.indexed_subsets.flat_row`, `flat_column` and `flat_key`, and
  `layouts.dense.rho.packed_pairs` and `packed_pair_index`.
- **The pin: `ogquery>=0.8,<0.9`** (#522, 29 Nov 2026; first `>=0.6,<0.7`,
  opengwas/ogquery#13, released as ogquery 0.6.0). 0.6 brings the index-space guard (§2)
  and the projection (§8b); 0.8 (opengwas/ogquery#24) `array_differences`'
  `eaf_logit_tolerance`, D2's bound in its own units. Every engine call that hands
  a reader an index names the space it came from (`expect_space=` / `expect_spaces=`):
  the reader's own where the index was read from that reader's release. A builder whose
  release has no manifest yet names the identity it will write (`identity=`); ragged
  completion writes its manifest before its Top-Hit build instead.
- **Splice checks every index it carries across releases against the right space.** The
  plan records SOURCE's spaces (`SplicePlan.source_spaces`, from its manifest). The proof
  reads an old index in those, and its image under the maps in the spaces of the identity
  splice minted for the new release (`spliced_spaces`), never in the space a reader of the
  staged release reports. A staged manifest naming another release is refused, not read.
- **The proof's answer part, as built (§8b, part 2).** `answer_reference` takes SOURCE's own
  question set (`ogquery.digests.reference_of`) and puts its index maps through the
  splice's: each kept `analysis_id` at its `analysis_map` image, each kept ALID at its
  `shared_map` image, in the new release's spaces. The dropped ids leave the spread: each is
  posed by the refusal probe (`store.query_digests.refused_analysis_ids`), which must
  refuse it as unknown. Up to 20 pruned ALIDs, at positions spread over the whole list with
  both ends included, join the ALID probes: SOURCE projected, and the spliced release, must
  both answer them empty. The pruned ALIDs are also looked up in bulk (`present_alids`).
  Before anything opens the spliced release for a query (the dropped-id probe, the cell
  proof's readers, the projection; `--prove-only` too), its shared axis is held to SOURCE's
  under `shared_map`: every ALID its sidecar holds, the count included, with a missing ALID
  on either side a difference (`ogquery.hybrid.misnamed_panel_rows`'s rule). A mismatch is
  refused there, naming the first row. The projection keeps only SOURCE's keys, so an extra
  ALID no association names would otherwise answer no question, and a release whose axis
  and arrays disagree would be refused on open, hiding which row. Both releases are
  then asked through `ogquery.digests.projected_arrays` and compared by
  `array_differences`, **exactly, `eaf` included**, with no tolerance: a drop re-derives no
  encoding plan, so every kept `eaf` code is carried byte for byte and decodes to the same
  value. Names are compared exactly too, as a drop changes none (§7). The Clump counts are
  left to validation. The report's `proof.answer_proof` gives the question count, the
  differences (0) and the pruned ALIDs asked.
- **D2's bound is the add's (§5), and its units are not yet `array_differences`'.** The bound
  `r/254` is in logit, while `array_differences` subtracts decoded frequencies; #522 must
  reconcile the two before it passes any `eaf` tolerance.
- **A spliced release can be proven again without its surgery:
  `splice-release SOURCE DEST <the same request> --prove-only`** (`prove_staged`). It runs the
  cell and answer proofs and `validate` on DEST, against SOURCE. It refuses a DEST whose last
  lineage entry is not this request's over this SOURCE (`source_release_id`, the
  fingerprint, `increment_release_id`, `dropped`, `added`, `store_id`), and writes nothing.
  Proof-only refuses `--reason` because it writes no lineage. A drop-only proof refuses
  `--source-record`, while an add or replacement proof can use it to check the Increment's
  pins against an attested SOURCE. An ordinary drop still accepts an unused attestation
  (§12). Its refusals of SOURCE are `plan_splice`'s.
- **`splice.py` is claimed by the `maintenance` component** (layer 4), beside
  `rewrite-release`, as `hybrid/complete.py` is by `completion`: it calls the Clumps,
  recount and validation owners, which a layer-3 module may not import.

## Considered options

- **Tombstones**: mark a dropped Analysis absent and leave its cells. Rejected by ruling 3: a
  reader that ignores a tombstone answers silently, which is this project's worst failure.
- **Extending the builders to accept an existing release as input**: append inside
  `build-hybrid` and `complete-hybrid`. Rejected. Completion refuses a completed source
  (`layouts/hybrid/complete.py:166`), and its one subset hook, `impute_analysis_ids`, still
  reads and rewrites the whole grid (`dense/complete.py:296`). Each builder would also gain
  a second mode with its own proof. Ruling 4 asks for one owner and one proof.
- **A new Store id per increment.** Rejected by ruling 2: every `OGS-00011:<analysis_id>`
  must keep resolving.
- **Re-deriving the encoding plan and baselines for the union, and re-encoding when they
  change.** Rejected in §5. Every kept `eaf` cell would be quantised a second time, so kept
  answers would change. Each increment would also cost at least the 1 h 42 m Dense `eaf`
  encode (**M**) plus the Overflow plane. The owner's D2 ruling accepts the bound instead.
- **Verifying an added Analysis's EAF orientation against the Increment's own consensus, or an
  external panel.** Rejected by D1. The Increment's own consensus is a weaker check, and a
  1-Analysis Increment cannot pass it at all. An external panel (`method: reference`) is a
  different method from the one OGS-00011 was built with.
- **An observed-only axis after an add.** Rejected: the union's axis includes resolved keys
  that the fold left with no association (§2), so a splice takes both releases' axes whole.
- **Carrying kept Clumps rows.** Rejected: a row's ambiguity depends on the whole axis
  (Context), and re-clumping every Analysis costs 591 s (**M**).
- **Rebuilding Rho whole on every splice.** Rejected. A Rho rebuild re-estimates every kept
  pair through a nonlinear minimiser, so kept answers would change. Carried pairs are
  byte-identical instead.
- **Filling a blank name from the Increment, or merging names per routing key as ADR 0066
  does.** Rejected in §7. The release cannot tell an unnamed variant from a disputed one, and
  recovering routing keys means re-reading every source.
- **Pinning by resemblance, or by a digest taken now of a file at a recorded path.** Rejected
  in §3. Neither establishes what a build read.
- **Splicing across a change in the ancestry fallback.** Rejected in §3. The change alters
  which kept Analyses a union build would impute.
- **Keeping a replaced Analysis's `analysis_index`** (replace in place). It saves at most one
  whole-grid rewrite, under 1 h (**E**), but makes replace a third operation with its own
  proof. Rejected.
- **Keeping, after a drop, the variants only dropped Analyses observed.** Rejected in §6.
- **Observed-Only support.** Not built: no Store that needs a splice is Observed-Only.

## Consequences

- An increment or erratum costs hours, not two days. The floor is the whole-release passes
  (§10), so batching Analyses into fewer splices is cheaper than many small ones.
- **`analysis_index` and `variant_index` are release-scoped** (§2). An index cached across a
  splice does not fail today: it names another Analysis or variant. The ogquery release #521
  needs makes every index-taking entry point check the `release_id` the index came from, so
  that a stale one fails loudly. The sibling walkthrough in `opengwasdb-stores` should say
  this when it documents `splice-release`.
- **Builds record their inputs by digest from #522 on**, with each row's effective assembly,
  the rsID policy and every disputed key. #327 records the LD panel's digest. A release built
  before them is spliced only with an attested `--source-record` from the registry, which the
  owner accepts (stores#546).
- ogquery gains a projected, limit-free form of its question set and the `release_id` guard
  (§2, §8), a cross-repository change that #521 needs before it can publish.
- A splice writes 0.3.1 at the Hybrid root when it carries a collision record. A drop
  without a record and the nested Dense Component retain 0.3.0. See §9 and
  `docs/store-format-compatibility.md`.
- The Increment's `eaf` is `float32`, which `--increment-of` must be able to force. Today
  the plan is measured (`build.py:2066` `_plan_joint_encoding`). A resumed build already
  loads a frozen plan instead (`build.py:2686` `_recorded_plan`), and that is the seam #522
  uses.
- **#522 depends on #327's `ld_panel_digest` reaching main.** #327 is on
  `orch/367-silent-errors`. Until it lands, the Increment's completion panel can be pinned
  only by what main records, and main records no panel identity: `ld_panel_id` is a constant
  label (`layouts/dense/complete.py:137`). So #522 refuses, by name, an Increment whose
  completion records no panel identity. It never falls back to `ld_panel_id`, or to
  matching ALIDs or panel EAF. SOURCE's panel identity can come from an attested
  `--source-record` (§3). The Increment's cannot, because the Increment is the release being
  checked.
