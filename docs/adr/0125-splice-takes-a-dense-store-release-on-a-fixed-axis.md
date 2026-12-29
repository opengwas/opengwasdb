# Splice takes a Dense Store Release, on a fixed variant axis

## Status

Accepted by the owner, Gibran Hemani (`explodecomputer`), on 29 December 2026
([#624](https://github.com/opengwas/opengwasdb/pull/624)). Epic [#508](https://github.com/opengwas/opengwasdb/issues/508),
milestone [#623](https://github.com/opengwas/opengwasdb/issues/623). Extends
[ADR 0112](0112-splice-analyses-into-and-out-of-a-hybrid-store-release.md), which takes a Hybrid
only; everything it decides for a Hybrid stands. Implemented, but for the splices on real data
(§8). *Corrected in implementation* marks what the code found to be otherwise.

**The owner's decisions** (Gibran Hemani, 29 December 2026; recorded on #508 and
opengwas/opengwasdb-stores#647):

- Dense Store Releases can be spliced. The first use adds UK Biobank Analyses to OGS-00009.
- The variant axis is the Store's. A new Analysis's variant that has no row there is dropped, and
  every variant that has one is kept, whether an Analysis observed it or the LD panel added it.

The rest is this ADR's.

## Context

OGS-00009 is Dense and Reference-Completed: 2,514 Analyses on 20,931,948 variants. Its last build
took 30,531 s and its completion 36,173 s (measured, `records/{build,complete}.json`). The first
Increment adds 1,154 Analyses: 674 from `ukb-d`, 124 from `ukb-a`, 107 from Mbatchou 2021 and 249
from Zoodsma 2025.

What the code and the Store hold, which this design rests on:

- **Only the layout check stops a Dense release.** `_refuse_source` (`layouts/hybrid/splice.py`)
  refuses any layout but Hybrid. The surgery on the Dense planes, their exact tables and the `n`
  grid (`splice_dense`), the SE coding (`splice_se`) and the pair estimates for the Rho Matrix
  already work on a Hybrid's Dense Component. `splice_n`, `splice_cpra` and `splice_reference_n`
  never name the Overflow or the shared axis.
- **A build can already take its axis from outside.** With a Variant Reference, routing keeps the
  reference's variants, and a source row it does not hold is dropped and counted
  (`variants/routing/route.py`, `FromReference`).
- **A completed axis already holds the panel.** Completion adds each panel variant its source
  lacks (`layouts/dense/complete.py`, `_union_variant_table`). A release built on SOURCE's
  completed axis lacks none, so completing it adds no row.
- **OGS-00009 has no EAF Baseline on 11,085,868 of its rows**, the ones completion added. It has
  one on 9,846,080, the rows its Analyses observed (measured, `eaf_baseline`).
- **A row without a baseline holds no coded frequency.** A cell with a frequency there is an exact
  exception, and an imputed cell reads the panel's frequency from `eaf_reference`, never from the
  plane (`ogquery/encoding/codec.py`, `decode_eaf`).
- **A Dense build records no `build_inputs`.** It does record its Admission rules, its reference
  sequence, its dbSNP table and its completion's panel digest. OGS-00009's rules are
  `admission/18`, which are main's today.
- Neale's list for `ukb-d` has 13,791,467 variants. 9,621,689 were observed in OGS-00009. About
  3,130,000 more are on its axis as panel rows, matched by rsID and alleles. About 1,040,000 are on
  neither (measured on the GRCh37 list, 29 December 2026).

## Decision

### 1. The axis is SOURCE's, and never changes

An add or a drop on a Dense release leaves `variants.tsv.gz`, every variant sidecar, the rsID index
and `on_panel` as they are, byte for byte. The splice only adds or removes columns. So there is no
shared map, no axis merge and no merging of names: a variant keeps the name SOURCE gives it.

- **After a drop, no row is pruned.** A row that only dropped Analyses observed stays. On the panel
  it holds the kept Analyses' imputed cells; off the panel it may hold nothing. The splice reports
  how many rows are left with no observed cell.
- ADR 0112 §6, which prunes, stays a rule for a Hybrid's Overflow variants.

### 2. An Increment is built on SOURCE's axis

```text
opengwasdb build-dense-vcf MANIFEST OUT --increment-of SOURCE …
opengwasdb complete-dense  OUT DONE     --increment-of SOURCE …
opengwasdb splice-release  SOURCE DEST  --add DONE | --drop ID,…
```

- `--increment-of` gives routing SOURCE's axis as its reference, by CPRA. It excludes
  `--variant-reference`.
- **A row that is not on the axis is dropped, and never silently.** The Admission record counts it
  as `off_axis`, the reason it already has for a row whose variant no axis holds. A new reason would
  move the Admission rule set, and a splice takes only a SOURCE built under the writer's own. The splice's lineage entry keeps, for each added Analysis, how many rows
  it had and how many were dropped, so the published release says so for good. `--plan` prints the
  same.
- An Analysis left with no association is refused, as in any build (#613).
- Completion must add no variant. If it would, the axes or the panels differ, and it refuses.
- An Increment may come from GRCh37 or GRCh38 files. ADR 0112 §3 refuses a mixture because a joint
  build drops a key declared under both assemblies, and a splice can't find such keys afterwards.
  Here each row is placed on a fixed GRCh38 axis and checked against the reference sequence, so no
  key's fate depends on another file.

### 3. What "the same as a rebuild" means

The reference is a **fixed-axis rebuild**: one build of SOURCE's Analyses and the Increment's, with
SOURCE's axis as its Variant Reference, completed against the same panel. The splice must equal it
wherever ADR 0112 §8 requires equality, with that ADR's permitted differences.

*Corrected in implementation, 29 December 2026.* The rebuild differs from the splice in two more
ways, neither of them a statistic:

- A joint build drops a key that a GRCh37 and a GRCh38 file both declare (§2). So the rebuild that a
  splice of lifted sources is held to takes those sources already lifted.
- A row that completion added, and that only an added Analysis observed, has no `source_cpra` in the
  splice, because the axis files are SOURCE's bytes (§1). The rebuild records the Analysis's.

A rebuild from the sources alone could hold more variants. That difference is the owner's decision,
not a defect, and §2 records its size.

### 4. A missing EAF Baseline is filled from the Increment

ADR 0112 §4 leaves such a row without a baseline and holds each added frequency as an exact
exception. For the first Increment that is up to 3.6 billion exceptions (1,154 Analyses on
3.13 million rows), about 43 GB before compression, and far past the 2% exception budget.

So on a Dense release, where SOURCE has no baseline and the Increment has frequencies, the baseline
is the Increment's own.

- **It equals the fixed-axis rebuild's.** A baseline is a median of the frequencies reported at the
  row, and SOURCE has none that count.
- **Only observed frequencies count** towards it. An imputed cell's is the panel's, which the
  build's own baselines never counted, so a row the Increment only imputes stays without one.
- **It changes no kept answer**, because no kept cell there is coded against a baseline (Context).
  The splice checks this and doesn't assume it: a kept cell that holds a residual code on a filled
  row refuses the splice.
- A row where SOURCE has a baseline keeps it, as ADR 0112 §5 decides.
- A Hybrid is unchanged. Its rebuild leaves these rows without a baseline too, because it folds the
  associations in after completion.

### 5. Pins

Every `build-dense-vcf` records `provenance.build_inputs` from now on. A release that predates it,
OGS-00009 included, is pinned by what it did record, and by the registry's attestation for the rest.

| Pinned | How |
|---|---|
| The axis | Equal, variant for variant, by SOURCE's CPRA sidecar. It replaces the Variant Reference and reference-panel pins |
| `on_panel`, `eaf_reference` | Equal, bit for bit |
| LD panel, method, `ancestry`, `min_cor`, `pca_thresh`, `max_components`, `r2_pred_basis` | Equal to `provenance.completion` |
| Admission rules | Equal to `provenance.admission.rules` |
| The build's other rules | Recorded in `build_inputs`, not pinned. *Corrected in implementation, 29 December 2026:* this row first pinned them. [ADR 0124](0124-record-significant-variant-disagreement-in-effect-consistency.md) already leaves them out of a 0.4.0 Increment's pins, and OGS-00009 was built under `effect_consistency/1`, before main's `/2`: the pin would have refused it. They judge a whole Analysis against its own source, and never which rows it keeps |
| dbSNP files the build consumed | `build_inputs`, or the attestation |
| Chain file | Recorded, not pinned: a lift places a row, and the fixed axis and the reference sequence judge it |
| Reference sequence, dbSNP table, Store Encoding, Association Coverage, `format_version` | Equal |
| EAF orientation settings | Equal. Each added Analysis is verified against SOURCE's baselines, as ADR 0112 §3 does |
| Ancestry fallback | Refused where the splice would switch it, as ADR 0112 §3 does |

Name disputes and collision records aren't pinned: they decide names, and the names are SOURCE's.

**What the spliced release records**, so that its next Increment can be pinned (added in
implementation): a `build_inputs` true of every Analysis in it. It holds the pins, SOURCE's
`variant_reference_sha256`, and `build_rules` and `source_assembly` only where they hold for the
whole release (spec §2c). A pin SOURCE never recorded, and an attestation gave, is listed in
`attested`. What the Increment's build read is in the lineage entry, whole.

**Admission counts** (added in implementation). A splice restates the release's Admission totals
(ADR 0112 §4). A Hybrid keeps each Analysis's counts for that. A Dense release keeps only their
totals, so on its own no Dense release could give up an Analysis.

- `--admission-record` gives the splice the Admission Record each build wrote beside its Store,
  oldest first. They are believed only where they are under the release's rule set, name every
  Analysis it holds, and add up to its totals, reason by reason. The seven published 0.4.0 Dense
  Stores each have one that does (checked 29 December 2026). An add needs none.
- The spliced release holds its totals alone, as any Dense release does.
- A lineage entry that added and dropped nothing no longer voids the totals. OGS-00009 has one, for
  its effect scales, and the check would have refused every add to it.

### 6. One splice, with the Hybrid's extra parts apart

The splice moves out of `layouts/hybrid/` into its own package, `opengwasdb/splice/`:

- **the core**: the request, the plan, the Analysis map, the lineage, provenance, `analyses.tsv`,
  derived data and the proof's driver;
- **the Dense grid**: today's `splice_dense`, `splice_se`, `splice_n` and the Dense half of the cell
  proof. It is told where the grid is: `dense/` in a Hybrid, the release itself in a Dense Store;
- **the Overflow**: the CSR surgery, the shared axis, the names and the pruning. Only a Hybrid's
  splice calls it.

There is one code path for the grid, not a copy. The move comes first and changes no behaviour: the
existing splice tests pass unedited, apart from their imports.

### 7. Derived data

As ADR 0112 §4: Top Hits, Clumps, the Indexed Variant Subsets and the overview are rebuilt by their
owners. Rho pairs between kept Analyses are carried byte for byte, and pairs with an added Analysis
are estimated.

### 8. Proof

ADR 0112 §8b's proof, without its Overflow and axis parts:

- every kept cell decodes to SOURCE's value, in every plane;
- every added cell decodes to the Increment's, within ADR 0112 §5's bounds;
- every variant file is SOURCE's bytes, and every baseline SOURCE had is unchanged;
- `validate` passes.

A new validation rule covers §4: a row with a residual `eaf` code has a baseline.

**Tests** extend the existing splice cases with a Dense release: add, drop, replace, an off-axis
variant, a filled baseline, a GRCh37 Increment, each new refusal, and more than one worker. A
test counts the reads of each plane.

**On real data**, before OGS-00009: a splice into a small completed Dense release, compared with a
fixed-axis rebuild. OGS-00015 (241 Analyses) builds and completes in under two hours.

### 9. Budget

For the first Increment into OGS-00009. The first two are scaled from its own records, by source
rows read and by Analyses. The third is a target, to be measured.

| Step | Time |
|---|---:|
| Build the Increment | about 8 h |
| Complete it | about 5 h |
| Splice, derived data and proof | 2 h |

Only the shards from column 2,048 on are written; the rest stay reflinked. No plane is read more
than once in the surgery and once in the proof.

*Added in implementation:* before the surgery, an add into an `int8_residual` release reads the
Increment's `eaf`, `se_exact` and mask twice, to fit each Analysis's SE model with the filled
baselines, and then to hold it to the SE gates (ADR 0112, ruling 10). Both passes run on the
workers. No plane of SOURCE is read for them.

### 10. Not covered

- **Observed-Only Dense releases.** Splice still refuses them. Their axis comes from their own
  sources, so a fixed axis would lose more. It can be added when one needs it.
- Widening an axis. That is a rebuild.

## Considered options

- **Rebuild OGS-00009 with all its sources.** About 31 h to build and complete, for 3,668 Analyses,
  and its 2,243 effect-scale corrections would have to be applied again. It would keep the dropped
  variants. It stays the fallback, and it can't remove a faulty Analysis quickly.
- **A separate Store for the new UK Biobank Analyses.** Needs no engine work. Rejected by the owner:
  there would be no Rho Matrix across the two sets.
- **Keep only variants that `ukb-b` observed.** Simpler to say, but it would impute about 3.1 million
  variants that `ukb-d` measured.
- **Convert OGS-00009 to a Hybrid and use today's splice.** Rejected: it would add an Overflow and a
  shared axis to a Store that needs neither.
- **Copy the splice for Dense.** Rejected: two proofs of one grid would drift apart.

## Consequences

- `CONTEXT.md`'s **Splice** and **Increment** stop saying Hybrid. The spec's §2b covers Dense
  lineage. ADR 0112 gets a note pointing here.
- The Store format does not change, and neither does ogquery.
- In opengwasdb-stores, ADR 0045 takes a Dense bundle and ADR 0046 lets OGS-00009 hold several UK
  Biobank sources. `publish-increment` drops its Hybrid-only check. This is one ticket of the same
  epic.
- An Analysis can be removed from the FinnGen, MVP and UK Biobank Stores without a rebuild.
