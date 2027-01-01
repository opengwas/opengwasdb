# OpenGWASDB Store Format Specification

Status: draft

Format versions written (§21.3):

- `0.4.0` by every builder and Reference Completion given `--byte-genome` and `--dbsnp`, and by `splice-release` of a 0.4.0 Hybrid (epic #525, issue #517, [ADR 0108](../adr/0108-indel-alids-are-normalised-against-the-release-assembly.md), ADRs 0110, 0111 and 0112 §11): 0.3.0's layout keyed by the **CPRA**, `chrom:pos:REF:ALT` normalised on GRCh38, with every statistic signed for ALT (§4.0, §5, §9), the manifest's `cpra_normal_form` and `provenance.reference_sequence` (§2), its names renamed from ALID to CPRA (§21.5) and dbSNP's integer rsid indexes (#524).
- `0.3.0`, `0.2.3`'s features with the variable-length ALID sidecar, the position sidecar and the `source_alid` sidecar, and without `variant_offsets.npy` (§4, ADR 0105), what only the validator read (§1.1, ADR 0102, #471) or a Hybrid Dense Component's own copy of the shared variants and Analyses (§16, ADR 0102 §4, #472), which builds and completions of a 0.3-series source without the reference flags write and `ogdb rewrite-release` derives from a `0.2.3` release (§21.4).
- `0.3.1` at a 0.3-series Hybrid root carrying a source-ALID collision record (§2c, §21.3; ADR 0112 §9); its Dense Component stays `0.3.0`.

Also readable: `0.2.3`, `0.2.2`, `0.2.1` and `0.2.0` (Zarr v3 with sharding, §10a; the fixed-width ALID index; indels spelt reference first from `0.2.2`, sorted before it), and `0.1.0` (Zarr v2); nothing else (§21). Sections below that name no version describe `0.2.2` and every later one.

This document defines the contract for valid OpenGWASDB Store Releases.
**0.3.0** adds the position and source-ALID sidecars and removes the variant row
offsets (§4). It keeps 0.2.3's features with the variable-length ALID sidecar in
place of the fixed-width ALID index (ADR 0105), and without `index.sqlite`'s
`metadata` and `variant_aliases` or the Top-Hit tiers' `abs_z` and `p_value`, so an
Observed-Only release carries no `index.sqlite` (§1, §18; ADR 0102, #471), and with a
Hybrid's Dense Component reading the shared variants and Analyses (§16, #472).
The **0.3.1** Hybrid root adds its source-ALID collision record, which its
builder writes, Reference Completion carries, and splice maintains. Its Dense
Component uses 0.3.0. A rewrite from 0.2.3 writes 0.3.0 (§21.4). This spec also
describes **0.2.3**, which every builder wrote from #338 to #467
(0.2.2 and the count of associations left out for an SE above 65,504, §7a); **0.2.2**,
what every builder wrote from #381 to #338: Zarr v3 with the sharding codec (§10a),
an indel's ALID spelt reference first (§4, ADR 0079), and a Ragged release's optional
`regions.tsv` (§1, §17);
**0.2.1**, which package 0.9.0 stamps a Ragged release carrying `regions.tsv`, its
indels sorted (issue #430); **0.2.0**, the same layout with neither, which every
builder wrote from #247 and the converter still writes; and **0.1.0** (Zarr v2),
which a reader still reads and a builder no longer writes. The four 0.2 releases
are "the 0.2 series" below wherever the layout is meant; 0.3.0 has the same layout.
Everything below that is not about the physical layout, the ALID index, the indel
ALID or the region table holds for all of them: statistic planes carry a
declared encoding (§6a), `z` is `int16` fixed point rather than `float16`, `eaf`
is a per-variant baseline plus a per-cell `int8` logit residual rather than a
`float32` plane, and `se` is either `float16` or — when the build measures the
fit and the saving — an `int8` residual from its EAF-predicted value.

**`0.1.0` is a reset, not a fifth version** (ADR 0041, issue #143). The format
carried `0.1`, then `1.0`, `2.0` and `3.0` through a single pre-release cycle,
and no store in any of them was published outside the core team. All four are
now refused rather than decoded, with a message that says rebuild; the shape
change from `MAJOR.MINOR` to `MAJOR.MINOR.PATCH` is what makes that refusal
reliable, since no reader — including one written before the reset — can read
`0.1.0` as `0.1`. The bytes are unchanged from `3.0`, which is why a `3.0`
release may be restamped rather than rebuilt (§21.4); every earlier version is a
different encoding and is rebuilt.

Sections that say "v0.1" below describe vocabularies and column contracts
settled early and unchanged since; they are not statements about
`format_version` `0.1`, which is a pre-reset format this build does not read.

Normative language:

- **MUST** indicates a requirement for a valid store.
- **SHOULD** indicates a recommended default that implementations may override with documented reason.
- **MAY** indicates an optional feature.

## 1. Store release envelope

A Store Release is a self-contained directory.

```text
manifest.json
index.sqlite               (0.2; from 0.3.0 only beside completion_quality, below)
analyses.tsv
overview.html
data.zarr/
variants.tsv.gz
variants.tsv.gz.tbi
variant_offsets.npy        (0.2 and 0.1 only)
variant_alid_utf8.npy      (0.3.0: the ALID sidecar, §4)
variant_alid_offsets.npy   (0.3.0)
variant_alid_keys.npy      (0.3.0)
variant_alid_order.npy     (0.3.0)
variant_position.npy                     (0.3.0: the position sidecar, §4)
variant_position_chromosomes.npy         (0.3.0)
variant_position_chromosome_offsets.npy  (0.3.0)
variant_source_alid_state.npy            (0.3.0: the source_alid sidecar, §4)
variant_source_alid_utf8.npy             (0.3.0)
variant_source_alid_offsets.npy          (0.3.0)
variant_cpra_utf8.npy                    (from 0.4.0: the CPRA sidecar, §4.0)
variant_cpra_offsets.npy                 (from 0.4.0)
variant_cpra_keys.npy                    (from 0.4.0)
variant_cpra_order.npy                   (from 0.4.0)
variant_source_cpra_state.npy            (from 0.4.0: the source_cpra sidecar, §4.0)
variant_source_cpra_utf8.npy             (from 0.4.0)
variant_source_cpra_offsets.npy          (from 0.4.0)
variant_source_alid_collisions.npy       (0.3.1 Hybrid root: the collision record, §2c)
variant_source_alid_collisions_known.npy (0.3.1 Hybrid root, a partial record only)
variant_alid_bytes.npy     (0.2 and 0.1 only)
variant_alid_rows.npy      (0.2 and 0.1 only)
variant_rsid_bytes.npy     (to 0.3.0)
variant_rsid_rows.npy      (to 0.3.0)
variant_rsid_index.npy           (from 0.4.0: dbSNP's integer rsid index, §4.0)
variant_rsid_index_rows.npy      (from 0.4.0)
variant_rsid_alias_merged.npy    (from 0.4.0: the alias index, §4.0)
variant_rsid_alias_current.npy   (from 0.4.0)
regions.tsv            (Ragged only, optional)
```

**From 0.4.0** the ALID-named entries above are renamed to CPRA (§4.0, §21.5): a 0.4.0
release carries `variant_cpra_*.npy` and `variant_source_cpra_*.npy` and none of
`variant_alid_*.npy` or `variant_source_alid_*.npy`, with the same dtypes and layout as
0.3.0's, and its position sidecar unchanged. Wherever this section says ALID sidecar or
`source_alid` sidecar of a 0.4.0 release, it means these.

`manifest.json` identifies the release and declares how to interpret it.
`index.sqlite` stores large fine-grained tables that are not practical as flat
text: Reference Completion Quality (§12). From format 0.3.0 that table is all it
holds, so it ships only in a Reference-Completed release, a Hybrid's in its Dense
Component, and the Store Reader never opens it (ADR 0102, #471). A 0.2 release
carries one in every release, with a `metadata` key/value table and a
`variant_aliases` alias map beside any `completion_quality`. `analyses.tsv` is the
sole source of truth for Analytical Metadata (§7a) — one row per Analysis;
`index.sqlite` MUST NOT also contain an `analyses` table. `overview.html` is a
generated, store-wide human-browsable rendering of `analyses.tsv`; it MAY be
regenerated from `analyses.tsv` and MUST NOT be treated as a second source of
truth — Ragged releases do not carry one (§11). `data.zarr/` stores compressed
numerical association arrays and layout-specific numerical indexes. Every
layout stores its high-cardinality variant axis in `variants.tsv.gz`, indexed
by `variants.tsv.gz.tbi`, and the sidecars beside it: in the 0.2 and 0.1 series
`variant_offsets.npy` mapping Store-local Variant Indices to BGZF row offsets,
which 0.3.0 does not carry (§4, #469); the ALID sidecar (from 0.3.0; §4) or, in
the 0.2 and 0.1 series, `variant_alid_bytes.npy`/`variant_alid_rows.npy`
supporting ALID lookup, the position sidecar (from 0.3.0; §4) answering a
genomic range, which the 0.2 and 0.1 series answer through the tabix index, the
`source_alid` sidecar (from 0.3.0; §4) naming each row's pre-liftover ALID, which
the 0.2 and 0.1 series hold in the table's `source_alid` column alone, and
`variant_rsid_bytes.npy`/`variant_rsid_rows.npy` supporting rsid lookup
(issue #109), which from 0.4.0 are dbSNP's integer rsid index and the alias index
(`variant_rsid_index*.npy`, `variant_rsid_alias_*.npy`, §4.0). The rsid files are
written by every layout and MAY be empty — a source that names no variants, or from
0.4.0 a release dbSNP names none of, indexes none — but a release whose
`variants.tsv.gz` carries rsids and whose index does not is invalid (§20):
every rsid lookup against such a release returns an empty result
indistinguishable from a real absence.

`index.sqlite` MUST NOT contain a `variants` table. The variant axis is
`variants.tsv.gz` plus the offset and search sidecars above; a relational copy
duplicated every column of the table it shadowed, was read by nothing, and
carried a `rsid` column that no builder populated — a fourth copy of the axis
that disagreed with the other three (issue #128).

The rsid index, and the 0.2 series' ALID index, are fixed-width arrays, because
that is what allows a binary search over them without parsing. An identifier too
wide for its slot MUST be left out of the index and the omission counted — never
cast into it.
Casting truncates, and two variants whose identifiers agree over the slot width
then share one key, so a lookup by either returns whichever row sorts first: one
variant answering to another's name, with nothing to show it (issue #127). An
ALID omitted this way stays reachable, resolved by exact scan over its position;
an rsid omitted this way is not resolvable by name, which is why the widths are
chosen from measured data and the omission is reported at build time. From 0.3.0
the ALID index is the variable-length sidecar (§4), which indexes every ALID,
however long, and omits none. From 0.4.0 the rsid index holds integers, and an rs
number too wide for its uint32 is refused when dbSNP's table is derived, so no named
row is ever left out of it (§4.0).

A Ragged release MAY carry `regions.tsv`, the region table its build recorded:
one row per region it kept rows for, of four kinds, of which only `cis` and
`significant_trans` rows are the regions Reference Completion fills (§17, issue
#430). It is a tab-separated text table beside `analyses.tsv`, written by the
same writer, and declared by the manifest's `regions` entry (§2), through which
a reader finds it; a release that carries it is stamped `format_version` 0.2.1 by
package 0.9.0 and 0.2.2 by every build since #381, whose indels are spelt reference
first (§21.3), and a release whose Association Coverage is not `cis` cannot be
completed without it.

This is the complete envelope for a standalone Dense or Ragged Store Release.
A Hybrid release additionally nests a `dense/` Dense Component directory
holding a Dense Store Release of its own, with `dense_to_shared.npy` mapping its
rows into the Hybrid release's shared variant table — see §16. From format 0.3.0
that component carries only `manifest.json`, `data.zarr/`, `dense_to_shared.npy`
and, when Reference-Completed, `index.sqlite`: no `analyses.tsv`, `overview.html`,
Variant Table, `.tbi` or variant sidecar, as it reads the Hybrid release's through
the map (#472). Before 0.3.0 it carried the envelope above as well. §20 requires every Store Release's
directory to be closed: no file or directory beyond what its `primary_layout`
legitimately produces per this section and §10/§11/§16/§17.

The root of a CPRA Hybrid may also carry `admission-counts.json`. Both
manifests declare the SHA-256 of that file as
`provenance.admission_counts_sha256` (§2).

Build and query commands operate on an explicit Store Release path. Directory naming, multi-store catalogues, default release selection, and remote API deployment are outside the store-format contract.

### 1.1 What each component is for

Every component a Store Release ships is in one of three classes
([ADR 0102](../adr/0102-what-a-store-release-ships.md)). A component is a file or directory in
the envelope, a Zarr array, a SQLite table, or an `index.sqlite` metadata key.

- **read**: the Store Reader reads it to answer a query. An *accelerator* is a read component
  that can be recomputed from the primary data and exists for speed.
- **provenance**: the Store Reader does not read it. It records how the release was made, and it
  cannot be recomputed from the release's other components.
- **convenience**: the Store Reader does not read it, and it can be recomputed. It is there for a
  person, or for a tool outside OpenGWASDB, to use directly, and no other component that such a
  tool can use presents the same facts. A convenience that restates shipped data
  (`variants.tsv.gz`, `variants.tsv.gz.tbi`) is checked against it by the `variant_table.*` rules
  (§20.0). A rendered report (`overview.html`) is regenerated, never read by any code, and never
  validated.

A component in none of the three classes is **dropped**: if it can be recomputed, whatever needs it
recomputes it. What only the validator reads is never, by that alone, a reason to ship it. ADR 0102
§2 states the rule as the steps a reviewer applies to a new component.

The table gives each component's class from format **0.3.0**, the version that applies these
decisions (epic #450). The ticket that moved a component to its class is in the last column;
0.2.x releases keep their envelope.

| Component | Where | Read today by | From 0.3.0 | Ticket |
|---|---|---|---|---|
| `manifest.json` | every release | Store Reader | read | — |
| `analyses.tsv` | every release | Store Reader; validator | read | — |
| `data.zarr` planes: `z`, `se`, `eaf`, `eaf_baseline`, `se_coefficients`, the exception and overflow tables; group metadata | every release | Store Reader | read | — |
| `data.zarr` `imputed` | Reference-Completed, 0.3 series and earlier | Store Reader (the presence mask) | read | — |
| `data.zarr` `eaf_reference` | Reference-Completed | Store Reader (reference EAF on imputed cells) | read | — |
| `data.zarr` `r2_pred` (in place of `imputed`, §15.1) | Reference-Completed, 0.4.0 | Store Reader (Association Status; `r2_pred` and `effective_n`, §19) | read | #556 |
| `data.zarr` `ragged/` cell arrays | Ragged; Hybrid Overflow | Store Reader | read | — |
| `data.zarr` `ragged/by_variant/` (By-Variant Index) | Ragged; Hybrid Overflow | Store Reader | read (accelerator, ADR 0060) | — |
| `data.zarr` `top_hits/<tier>/` `variant_index`, `analysis_index`, `analysis_offsets`, `z`, `se`, `eaf` (Top-Hit Index); with `imputed` on a Reference-Completed release of the 0.3 series or earlier, and `r2_pred` on a Reference-Completed 0.4.0 one | every release | Store Reader | read (accelerator) | — |
| `data.zarr` `indexed_subsets/<name>/` | Dense, optional | Store Reader | read (accelerator, optional; §10b) | — |
| `data.zarr` `rho/` | Dense, optional; a Hybrid's Dense Component, optional (`dense/data.zarr/rho`, with `overflow_only`); no release carries one | Store Reader | read, optional: ships only once the Store Reader reads it | #496 |
| `data.zarr` `top_hits/p_5e_08/clumps/default/` `lead`, `r` (the Clumps, §18.1) | every layout, optional, from 0.3.0; 15 published Stores carry them (OGS-00006, 00009, 00011–00017, 00024–00027, 00032 and 00033), clumped before #519 and so without `ld_stores_y` or `ld_stores_mt`, which means their Y and MT rows are absent (§18.1, ADR 0109 decision 5) | validation, through the Store Reader's `TopHitTier.clumps` (#418); no query yet: the Top-Hit Query from #419 | read (accelerator, optional, with the LD Store it needs recorded; ADR 0106 §11): ships only once a query reads it (#419) | #418, #419, #420 |
| `data.zarr` `on_panel` (Reference Panel Membership) | Dense Reference-Completed | validator only | provenance | — |
| `data.zarr` `top_hits/<tier>/abs_z`, `p_value` | every 0.2 release; none from 0.3.0 | validator only (0.2: `top_hits.abs_z` holds them to what `z` implies) | dropped: the validator recomputes them from `z` | #471 |
| `variant_rsid_bytes.npy`, `variant_rsid_rows.npy` | every release of the 0.3 series and earlier; none from 0.4.0 | Store Reader (rsID lookup; from 0.3.0, inverted, a row's rsID) | read (and inverted, for the rsID of a row) | #469 |
| `variant_rsid_index.npy`, `variant_rsid_index_rows.npy` (the rsid index), `variant_rsid_alias_merged.npy`, `variant_rsid_alias_current.npy` (the alias index; §4.0) | every release from 0.4.0, in place of the string files; a Hybrid's root, not its Dense Component | no reader yet: specified for ogquery's 0.4.0 reader | read (the rsid index also inverted, for the rsid of a row) | #524 |
| `variant_alid_bytes.npy`, `variant_alid_rows.npy` | every 0.2 release; none from 0.3.0 | Store Reader (0.2.x); validator | dropped: replaced by the variable-length ALID sidecar, which is read | #467 |
| `variant_alid_utf8.npy`, `variant_alid_offsets.npy`, `variant_alid_keys.npy`, `variant_alid_order.npy` (the variable-length ALID sidecar, §4) | every release from 0.3.0 | Store Reader (`by_alid`, `lookup`, `identity_by_indices`); validator | read | #467 |
| `variant_position.npy`, `variant_position_chromosomes.npy`, `variant_position_chromosome_offsets.npy` (the position sidecar, §4) | every release from 0.3.0 | Store Reader (`range_phewas`, `range`); validator | read | #468 |
| `variant_source_alid_state.npy`, `variant_source_alid_utf8.npy`, `variant_source_alid_offsets.npy` (the `source_alid` sidecar, §4) | every release from 0.3.0 | Store Reader (`variants_table()`, the `source_alid` of a resolved row and of a record); completion; the validator's source-fidelity join; validator | read | #470 |
| `variant_cpra_utf8.npy`, `variant_cpra_offsets.npy`, `variant_cpra_keys.npy`, `variant_cpra_order.npy` (the CPRA sidecar, §4.0) | every release from 0.4.0, in place of the ALID sidecar | no reader yet: specified for ogquery's 0.4.0 reader | read | #517 |
| `variant_source_cpra_state.npy`, `variant_source_cpra_utf8.npy`, `variant_source_cpra_offsets.npy` (the `source_cpra` sidecar, §4.0) | every release from 0.4.0, in place of the `source_alid` sidecar | no reader yet: specified for ogquery's 0.4.0 reader | read | #517 |
| `variant_source_alid_collisions.npy`, `variant_source_alid_collisions_known.npy` (the collision record, §2c) | Hybrid from #522 fix round 11 (absent in a release built before it) | splice's §7 merge and names proof; completion (carried); validator | read | #522 |
| `variants.tsv.gz` | every release | Store Reader on 0.2.x (`variants_table()`, the rsID and `source_alid` of a resolved row); from 0.3.0 no query (#469) and no completion (#470); validator | convenience: derived from the sidecars, for tabix, bedtools and R | #465, #469, #470 |
| `variants.tsv.gz.tbi` | every release | Store Reader (`range_phewas` on 0.2.x, through tabix; 0.3.0 asks the position sidecar); validator | convenience: rebuilt with `tabix -s1 -b2 -e2 -c'#' variants.tsv.gz`, or `Rsamtools::indexTabix()` | #468, #469 |
| `variant_offsets.npy` | every 0.2 release; none from 0.3.0 | Store Reader on 0.2.x (the variant count; `by_index`); validator | dropped: the ALID sidecar counts the variants, and nothing seeks a row of the table | #469 |
| `overview.html` | Dense; Hybrid | nothing | convenience: derived from `analyses.tsv` and `manifest.json`, rewritten by `ogdb regenerate-overview` | — |
| `regions.tsv` | Ragged, optional | completion; validator; `ogdb info` | provenance: the build's region boundaries and leads (§17) | — |
| `index.sqlite` | every 0.2 release; from 0.3.0 a Reference-Completed one (not a Hybrid's outer release) | nothing from 0.3.0; on 0.2, the Dense and Hybrid query facades (the `variant_aliases` fallback) | provenance: present only to hold `completion_quality`, so only in a Reference-Completed release; the Store Reader never opens it | #465, #471 |
| `index.sqlite` table `completion_quality` | Reference-Completed | completion (the `analyses.tsv` roll-up); `check-observed-view` | provenance: Reference Completion Quality (§12), which needs the LD Reference Panel to recompute | — |
| `index.sqlite` table `metadata`: keys `dense`, `n_variants`, `n_analyses`, `schema_version` | Dense; Hybrid; 0.2 only | validator (`dense`, 0.2); nothing (the other three) | dropped: `manifest.json` and the arrays carry the same facts | #471 |
| `index.sqlite` table `variant_aliases` | Dense; Hybrid; 0.2 only | Store Reader (0.2: fallback after an rsID index miss); validator (0.2) | dropped: empty in every release measured, and the rsID sidecar covers it; from 0.3.0 an rsID the rsID index lacks is a miss | #471 |
| `dense` (the Dense Component), with its `manifest.json` and `data.zarr` | Hybrid | Store Reader | read | — |
| `dense_to_shared.npy` (in `dense`) | Hybrid | Store Reader (every variant question about the Dense Component, from 0.3.0); validator | read | #472 |
| `dense/variants.tsv.gz` and its `.tbi`, `dense/variant_offsets.npy`, `dense/variant_alid_*.npy`, `dense/variant_position*.npy`, `dense/variant_rsid_*.npy` | Hybrid, 0.2 only | nothing from 0.3.0, which does not ship them; on 0.2, the validator, completion and the Indexed Variant Subset builder (the Hybrid query reads the shared axis on every format) | dropped: the shared sidecars through `dense_to_shared.npy` replace them | #472 |
| `dense/analyses.tsv` | Hybrid, 0.2 only | nothing from 0.3.0; on 0.2, completion (its `n_missing_se_out_of_range`) and the validator | dropped: it repeats the root `analyses.tsv`, undercounts Top-Hit Counts (issue #107), and its one fact the root lacks, the Dense Component's own `n_missing_se_out_of_range`, no reader needs (§16) | #472 |
| `dense/overview.html` | Hybrid, 0.2 only | nothing | dropped: the root `overview.html` presents the same Analyses | #472 |
| `dense/index.sqlite` | Hybrid: every 0.2 release; from 0.3.0 a Reference-Completed one | nothing from 0.3.0; on 0.2, the nested query facade | provenance, as `index.sqlite` above (Reference-Completed only) | #471, #472 |

## 2. Manifest contract

Every Store Release MUST contain `manifest.json`.

Required fields:

| Field | Meaning |
|---|---|
| `store_id` | Stable identity of the logical Store |
| `release_id` | Identity of this immutable release |
| `format_version` | Store format version |
| `primary_layout` | `dense`, `ragged`, or `hybrid` |
| `association_coverage` | What the release retains of each source Analysis's associations: `gwas`, `cis`, `cis_and_signals` or `signals_only` (§2a) |
| `completion_state` | `observed_only` or `reference_completed` |
| `reference_assembly` | One genome assembly for all coordinates in the release |
| `created_at` | Release creation timestamp |
| `provenance` | Source and build provenance object |
| `encoding` | How the statistic planes are encoded (§6a). Required in every readable release; the pre-reset formats that omitted it are refused (ADR 0041) |

A Ragged release that carries `regions.tsv` (§1, §17) MUST also declare it, and a
release that carries none MUST NOT have the field:

| Field | Meaning |
|---|---|
| `regions` | The region table: `{"path": "regions.tsv", "sha256": <hex SHA-256 of the file's bytes>}`. A Reference-Completed release declares its source's entry unchanged, since it carries the file byte for byte |

A 0.3.0, 0.3.1 or 0.4.0 release that carries the Clumps of its 5e-8 tier (§18.1, ADR 0106) MUST also
declare them, and a release that carries none MUST NOT have the field. No earlier format
carries them. A Hybrid release declares them in both manifests, its root's and its Dense
Component's:

| Field | Meaning |
|---|---|
| `clumps` | `{"tier": "p_5e_08", "configuration": "default"}`: the tier clumped and the one stored Clumping Configuration. The provenance is the group's `clumps` attribute (§18.1). Written last by the step that writes the component, so a release whose step was interrupted carries a group it does not declare, which `validate` fails |

**From format 0.4.0** (issue #517, ADR 0108 §8–§9) a release MUST also declare the form
its keys and signs take, the reference sequence they were formed against, and what
forming them dropped. Each entry is a JSON object holding exactly the keys the table
gives, every value a JSON string unless the table says otherwise; none is ever `null`. A
release of an earlier format MUST NOT carry `cpra_normal_form`: the key is absent, not
`null`, and the release's form is derived from its stamp (§21.2). A Hybrid release
declares `cpra_normal_form`, `provenance.reference_sequence` and `provenance.admission`
in both manifests, its root's and its Dense Component's, each equal in the two;
`provenance.dbsnp` it declares in its root manifest alone, since its Dense Component
carries no Variant Table (§16).

| Field | Meaning |
|---|---|
| `cpra_normal_form` | `{"alleles": "ref_alt", "signed_for": "alt", "indels": "left_aligned", "sequence": {"assembly": "GRCh38", "digest": <sequence digest>}}`: three strings and `sequence`, an object of two strings. A 0.4.0 release holds exactly these values: its keys are CPRAs (§4.0), its statistics are signed for ALT (§5), and its indels are left-aligned against the sequence named. `sequence.assembly` equals `reference_assembly`. `sequence.digest` is the **sequence digest** defined below, 64 lower-case hex characters |
| `provenance.reference_sequence` | The Byte Genome the build read (ogquery's `ogquery.genome`, ogquery ADR 0003), seven keys: `assembly`, equal to `reference_assembly`; `digest`, the sequence digest, equal to `cpra_normal_form.sequence.digest`; `sha256`, the lower-case hex SHA-256 of the Byte Genome's data file, its sidecar's `data_sha256`; `format` and `format_version`, the sidecar's, `"ogquery-byte-genome"` and `"1.0"` (a string, not a number); `path`, the data file as the build was given it, which is information, not identity; and `source`, an object, the sidecar's `provenance` copied whole (the FASTA it was derived from, with that file's SHA-256, who derived it and when) |
| `provenance.dbsnp` | The dbSNP release the release's rsids were joined from (§4.0, ADR 0110), a recorded build input as `provenance.reference_sequence` is: an object of exactly seven keys, `build`, `reference`, `vcf`, `merged`, `table`, `variants` and `aliases`, whose types and values §4.0 defines. A Hybrid's root manifest carries it and its Dense Component's does not |
| `provenance.admission` | The build's Association Admission totals (ADR 0072), so the release itself says what forming its CPRAs dropped: `{"rules": <string>, "dropped": {<reason>: <integer>, …}}`. `rules` names the rule set the build applied, `"admission/17"` or a later one. `dropped` has one key per reason of that rule set and no other, each a JSON integer of at least `0`: the rows dropped for that reason, summed over every Analysis. The full record stays beside the release (ADR 0072, D8); this restates its totals. A Reference Completion keeps its source's |

### Admission counts for a CPRA release

A Hybrid Build, including an Increment Build, writes
`admission-counts.json` at the Store root. It holds `rules` and
`analyses`. The rule set is the one in `provenance.admission`.
`analyses` maps every current Analysis ID to its dropped counts by reason.
Only nonzero counts appear in a row, and an empty object records an Analysis
with zero rejections. IDs and reasons are unique. The file contains counts
alone. The full Admission Record, including any source-row logs, lives beside
the Store.

Both manifests bind the exact same root file with
`provenance.admission_counts_sha256`. Reference Completion carries the file
and its declaration byte for byte. Splice retains counts for the kept Analyses
and adds counts from the Increment. Its proof verifies the new membership,
the counts and the matching totals in both manifests. The Registry moves the
summary with the Store during publication.

Earlier CPRA Hybrids may carry aggregate totals alone. Zero totals and a
known current membership establish zero counts for each Analysis. One
Analysis accounts for all counts of a current aggregate. An aggregate can be
preserved when every Analysis it covers is retained. Partial removal requires
exact counts for the retained members and refuses when they cannot be
established. A splice that proves current aggregate totals without individual
counts records `admission_membership_proven` in its lineage. Summaries and
trusted current totals are required before relying on a previously spliced
release's Admission declaration. An entry that added and dropped no Analysis
(`rescale-effects`, `repair-sample-sizes`) leaves the totals as proven as it found them.

A Dense release holds its totals alone and never `admission-counts.json`. To drop one of its
Analyses, `splice-release --admission-record` takes the Admission Record of each build that made
it, oldest first: its own, then each Increment's since. Together they must be under the
release's rule set, name every one of its Analyses, and add up to its totals, reason by reason
(ADR 0125 §5).

**The sequence digest** (ADR 0108 §9) is the SHA-256, in lower-case hex, of one ASCII
line per primary contig the sequence holds, in the variant order (`1`–`22`, `X`, `Y`,
`MT`): the contig's chromosome label (§4), a tab, its length in bases, a tab, the
lower-case hex SHA-256 of its upper-cased sequence, and a newline. Line wrapping,
compression, case, contig naming (`chr1` or `1`) and contigs off the primary assembly do
not enter it, so a FASTA and the Byte Genome derived from it give one digest:
`263979d2475a76b5396c58dbeee0138d3548cf5011f53f2189662466c789e258` for
`/data/opengwasdb/reference/grch38/GRCh38.primary.fa.gz`. `ReferenceSequence.digest()`
computes it, from the bytes, never from a recorded value.

**Both the digest and the file's SHA-256 are recorded**, because they answer different
questions. The digest names the *sequence*: it is what a CPRA is relative to, and what
two releases must share to be joined (§21.2). It cannot name the *file*: the FASTA, a
re-compressed copy and the Byte Genome all give it. The SHA-256 names the one 3.1 GB
file the build read, so a person or a later build can fetch that file, and check a copy
of it with one hash before trusting its sidecar, where the digest alone would need the
contig table to recompute.

**The Byte Genome is required** (ADR 0108, Implementation item 4). It is given by one
option, `--byte-genome PATH`, on every build, every `complete-*`, `ogdb validate` (§20.1)
and #518's `to-cpra`. A build that writes 0.4.0, and every `complete-*`, MUST refuse to run
without it, before reading a source, naming the option: no 0.4.0 path settles a REF any
other way. Each MUST refuse, before it forms a CPRA, a Byte Genome whose digest computed
from its bytes differs from its sidecar's `sequence_digest`, or whose data file's SHA-256
differs from the sidecar's `data_sha256` (`ByteGenome.verify`). A Reference Completion
MUST also refuse one whose digest is not its source's `cpra_normal_form.sequence.digest`,
naming both digests, and keeps its source's two entries. This paragraph is the one
statement of these refusals; other sections point here.

Reference-Completed releases MUST additionally declare:

| Field | Meaning |
|---|---|
| `ld_reference_panel` | The panel defining the Reference Variant Set and LD resources |
| `reference_completion_method` | Algorithm, software, version, and parameters used for imputation |

Observed-Only and Reference-Completed releases for the same source collection SHOULD share `store_id` and use different `release_id` values.

A release derived from another one — by migration or reference completion — is a new immutable release with its own identity: it MUST NOT reuse the source's `release_id`, and MUST record a fresh `created_at`. The restamp migration additionally records the source `release_id` in its provenance (§21.4).

Published releases are immutable, but for the in-place cases §21.4 lists. Enhancing an Observed-Only release to Reference-Completed produces a new release.

### 2a. Association Coverage

`association_coverage` states **what the release retains**, independently of its
Primary Storage Layout and Completion State (ADR 0009, ADR 0064):

| value | the release retains |
|---|---|
| `gwas` | every association the source reports, genome-wide |
| `cis` | a cis window around each Analysis's target, and nothing else |
| `cis_and_signals` | a cis window plus significant signals elsewhere |
| `signals_only` | significant signals and their flanks, with no cis window |

`full` is the pre-#298 spelling of `gwas`. A reader MUST accept it and report
`gwas`; a build MUST NOT write it, and neither MUST a derivation — a converted,
restamped or amended release states the vocabulary the deriving package writes,
not the spelling it read (§21.0).

A `dense` or `hybrid` release has a cell for every (variant, Analysis), and a
missing cell there means the source did not report the association — which is
what Reference Completion imputes. So a `dense` or `hybrid` release MUST
declare `gwas`, and a release declaring anything else is invalid. A `ragged`
release is the list of associations kept, so absence states itself and it MAY
declare any of the four. Validators reject a release outside this rule (ADR
0064).

### 2b. Release lineage (`provenance.lineage`)

A release written by `opengwasdb splice-release` (ADR 0112; #521, #522), by
`opengwasdb repair-sample-sizes` (§21.4, ADR 0118, #588), or by `opengwasdb rescale-effects`
(§21.4, ADR 0122), is a new release of the same Store. It has a fresh `release_id` and `created_at`, and it records in
`provenance.lineage` the releases it derives from: a list, oldest first, with one entry
per splice. The first splice of a release starts the list, and each later splice copies
it and appends one entry. A Hybrid's root and Dense Component manifests carry the same list. A
release that was never spliced has no `lineage` key.

| Key of an entry | Meaning |
|---|---|
| `source_release_id` | the release this splice read |
| `source_fingerprint` | that release's content as the splice read it: `algorithm` (`opengwasdb-release-fingerprint-v1`), `sha256` over every file's relative path and size and the content of every `manifest.json`, `analyses.tsv`, `zarr.json` and `index.sqlite`, and `n_files` (ADR 0112 §9) |
| `increment_release_id` | the Increment whose Analyses it added, or `null` when it only dropped |
| `added`, `dropped` | `analysis_id` lists; an id in both was replaced |
| `n_analyses_before`, `n_analyses_after` | Analysis counts of the source and of this release |
| `source_record` | `null`, or an object of key → value pairs: the facts the source did not record that the splice used, attested by the registry and accepted by the owner (ADR 0112 §3); `null` for a drop, which uses none (ADR 0112 §12). Keys: `rsid_conflict_policy`, `source_assembly`, `variant_reference_sha256`, `reference_panel_sha256` (`null` when the build took none), `ld_panel_digest`, `indexed_subsets` (name → `variant_list_path`, `overflow_only`), `attested_by`, `evidence` (the records each value was read from) |
| `se_fit` | *(optional: an entry written before ADR 0112's ruling 10 has none, and `manifest.lineage` does not require it)* `null`, or, for an add into a release whose `se` is `int8_residual` (ADR 0112 §5, ruling 10): `residual_range` (the release's, frozen), `exception_budget` and `relative_error_budget` (the gates it was held to), and `analyses`, one record per added Analysis: `analysis_id`, its `se_coefficients` row as fitted, `se_cells` (its SEs), `se_exceptions`, `se_exception_fraction`, the same three over its observed cells alone (`se_observed_cells`, `se_observed_exceptions`, `se_observed_exception_fraction`, which `exception_budget` holds; absent from an entry written before ruling 10's amendment of 31 December 2026) and `se_worst_relative_error` (each decoded SE against the Increment's exact one) |
| `completion_reference_n` | *(optional, #579)* present only where an add filled `completion_reference_n` (§7a) for a SOURCE completed before #587's ruling, which records none: `filled_from` (`sample_size`), `analyses` (the kept `analysis_id`s given a value) and `why` |
| `proof` | *(optional, #579)* `deferred` where the splice was written with `--defer-proof`, without its proof and `validate`; `splice-release --prove-only` runs both later |
| `increment_rows` | *(a Dense add's alone, ADR 0125 §2)* one record per added Analysis, in order: `analysis_id`, `rows_read` (the rows its source gave) and `off_axis` (how many of those had no row on the release's fixed Variant Axis, so were dropped) |
| `increment_build_inputs` | *(a Dense add's alone)* the Increment's own `provenance.build_inputs` (§2c), whole |
| `reason` | the operator's free text, e.g. a Release Erratum's reference, or `null` |
| `at`, `tool`, `opengwasdb_version`, `opengwasdb_git_hash` | when and by what the splice ran |

`lineage` lives in `provenance`, not at the top level. Some writers rewrite a manifest
through the Store Reader's manifest model, which drops top-level keys it does not know, and
`provenance` is carried whole (ADR 0112 §9). `analysis_index` and `variant_index` are per
release (ADR 0002, ADR 0112 §2): no entry records an index, and an Analysis is followed
across releases by `analysis_id`, and an index is valid only with the `release_id` it came
from. `lineage` records how a release was made and leaves the format stamp to its
other features (§21.1, *A record of how a release was made*, ADR 0112 §9).
The last entry's `source_release_id` and
`source_fingerprint` together name the release a publication must still find live: the
`release_id` alone does not, since an in-place post addition keeps it (ADR 0112 §9). The rule
`manifest.lineage`, added with #521, holds the last entry to the release:
`n_analyses_after` equals `n_analyses_before − |dropped| + |added|` and the row count of
`analyses.tsv`, every added id is a row, and no dropped id that was not re-added is.

### 2c. Build inputs (`provenance.build_inputs`)

From #522 every Hybrid build records the facts a splice pins an Increment to (ADR 0112 §3),
each taken when the build read its input. Reference Completion carries this provenance.
The collision record declares separate files and determines the Hybrid root's stamp (§21.3).

| Key | Meaning |
|---|---|
| `variant_reference_sha256`, `reference_panel_sha256` | the sha256 of the file the build read, `null` for an input it was not given |
| `rsid_conflict_policy` | `refuse` or `drop` (ADR 0066) |
| `build_rules` | the rule sets that decide what a build admits: `admission`, `effect_consistency`, `unassociated_off_panel`, each a versioned name |
| `source_assembly` | one record per Analysis: `analysis_id`, its effective `source_assembly` |
| `rsid_disputes` | `alids`: every variant a disputed routing key reached, whose name the build withheld; `n_keys`: how many routing keys its sources disputed, or **`null`, unknown**. A splice that changes membership, a drop included, writes `null`: its variants are the builds' records merged, and keys are not counted across builds. A reader MUST NOT read `null` as 0. An add's record lists SOURCE's variants (whatever SOURCE's `kept_unknown` says), the Increment's, and every row the merge withheld a name at (two names), and carries `kept_unknown`: `true` where SOURCE recorded no disputes or its own record says `true`, so the kept rows' blanks cannot be told apart and a later splice MUST keep them; `false` otherwise. A build's record carries no `kept_unknown`; any value other than `true` or `false` is refused (ADR 0112 §7) |
| `source_alid_collisions` | the collision record's entry: `{"n_rows", "kept_unknown"}`, and `"n_known"` where `kept_unknown`. The rows are not here: they are `variant_source_alid_collisions.npy` beside the Variant Table, `<u4`, strictly ascending, the shared rows two source origins collided onto (a liftover collapse, two assemblies), which the build wrote with no `source_alid` for that reason (ADR 0105 §8); a mixed-assembly build can collide millions. The sidecar's none is also a row no source observed; this record tells the two apart, and splice's merge reads it (ADR 0112 §7). A *partial* record (`kept_unknown: true`) also holds `variant_source_alid_collisions_known.npy`, the rows whose status it decides; every other row's is unknown and inferred from observation. Every build writes a whole record; completion carries it, renumbered by ALID. An add's record is SOURCE's at the rows it keeps, the Increment's, and every row the merge itself collided, partial where SOURCE's kept rows are unknown (SOURCE records none, or a partial record): it then decides the rows only the Increment brought. A drop keeps the kept rows'. Absent, the release records none (built before it); present and `null` or malformed, it is refused, never read as absent. An Increment without a whole record is refused |

A 0.4.0 Hybrid build records the two digests alone, `variant_reference_sha256` and
`reference_panel_sha256`, taken once as it starts; the other keys are the 0.3 series' (its
names come from the pinned dbSNP table, ADR 0110). A 0.4.0 Increment records the CPRA pins
beside them: `cpra_normal_form`, `byte_genome_sha256`, `dbsnp`, `dbsnp_inputs` and
`source_assembly` (ADR 0112 §11). A 0.4.0 release built before this records none, and an
Increment's `--source-record` attests its digests in their place.

A 0.4.0 `build-dense-vcf` build records, from ADR 0125 on, `variant_reference_sha256`, those
CPRA pins, and a `build_rules` of `admission` and `effect_consistency`. A Dense Increment must
share the CPRA pins but `source_assembly` (its rows are placed on a fixed axis, whatever they
were lifted from) and not `build_rules`, which it only records. A Dense release built before
this records none, and an Increment's `--source-record` attests its `dbsnp_inputs`.

A Dense release a splice added Analyses to records what is true of all of it, and so pins its
next Increment as a built one does (ADR 0125 §5): the CPRA pins, which every Increment shares
with its release; `variant_reference_sha256` as its source recorded it, since its axis is still
its source's; `build_rules` only where the source and the Increment were built under the same;
and `source_assembly` only where the source recorded its own Analyses'. **`attested`** lists the
keys whose value its source never recorded and an accepted attestation gave (`dbsnp_inputs`);
the lineage entry's `source_record` names the attestation. A drop carries the source's.

An Increment (`build-hybrid` or `build-dense-vcf` with `--increment-of`) also records
`increment_of`: the `store_id` and `release_id` of the release it was built for. A 0.4.0 one
records `increment_source` too: the path that release was read at and the attested facts it was
pinned by, and for a Dense Increment always its content fingerprint (`source_fingerprint`),
which the Increment's completion holds the release to.

A Dense Increment has its release's Variant Axis, row for row, and records in
`increment_rows.analyses`, for each Analysis, `rows_read` from its source and how many of them
were dropped as `off_axis`, having no row on that axis (ADR 0125 §2). Its completion adds no
variant.

A 0.3.1 Hybrid root MUST declare the collision record and hold exactly the files its
entry names. Both arrays are one-dimensional `<u4`, strictly ascending, with rows in
the shared Variant Axis and sizes equal to their manifest counts. A recorded collision
has no `source_alid`. A legacy 0.3.0 Hybrid has neither the entry nor either file. The
entry and files belong to the Hybrid root alone. The nested Dense Component remains
0.3.0 and uses the shared axis through `dense_to_shared.npy`.

An Increment of a release whose `se` is `int8_residual` also carries **`se_exact`**: every
SE at the source's `float32` (§6a, #355), NaN where `se` holds none, beside its `float16`
`se` plane, whose values are its `float16` rounding. It is `dense/data.zarr/se_exact`
(variant × Analysis, the Dense plane's role and layout; `data.zarr/se_exact` in a Dense
release) and `data.zarr/ragged/se_exact`
(one per association, an association sequence's), written by the build from the values it
holds until its plan is chosen and carried by its completion, a kept fill at its `float32`
(ADR 0112 §3, §5). A splice codes each added SE from it, and refuses an Increment of such a
release that carries none; a splice writes none into the release it publishes, and no
other release holds it. A reader ignores it: `se` is the plane the plan declares.
It is `float32`, the shape of `se`, and never infinite. Validation holds it to all of this
(`se_exact.increment_only`, `se_exact.shape`, `se_exact.dtype`, `se_exact.se_plane`,
`se_exact.rounds_to_se`,
`se_exact.missingness`, `se_exact.finite`, §20.0), the cell rules folding over the shared
association scan, and a completion refuses a source whose `se_exact` and
`se` disagree on which cells hold an SE, before it seeds a cell from it.

## 3. Identity and terminology

An **Analysis** is one statistical analysis of one Trait. An Analysis produces associations between that Trait and variants.

A **Trait** is a measured or derived outcome. `phenotype` is treated as a synonym in user-facing descriptions, but the canonical term is Trait.

A Store Release contains one or more Analyses. Analysis metadata MUST be sufficient to interpret stored effect scales, sample-size semantics, and source provenance.

## 4. Variant identity and variant table

Each Store Release MUST contain a Store Variant Table.

### 4.0 The CPRA (from format 0.4.0)

*Introduced in 0.4.0* (issue #517, epic #525, [ADR 0108](../adr/0108-indel-alids-are-normalised-against-the-release-assembly.md)).
It replaces the ALID of the 0.3 series and earlier (§4.1), which a 0.4 reader still
reads in those releases.

**The key.** From 0.4.0 the canonical within-Store variant key is the **CPRA**, a
variant's normalised VCF representation on GRCh38:

```text
chrom:pos:REF:ALT
```

- `chrom` is a primary contig's canonical label, `1`–`22`, `X`, `Y` or `MT`, normalised
  from a source's spelling as an ALID's is (ADR 0052): `chr1` is `1`, `23` is `X`. A
  CPRA exists only on these 25 contigs: a site on any other is dropped (below).
- `pos` is the 1-based GRCh38 position of REF's first base, in decimal, at least 1, with
  no sign and no leading zero.
- `REF` is the bases GRCh38 carries from `pos` for as many bases as REF has, read from
  the Byte Genome the manifest names (§2). It is never a source's word for it alone.
- `ALT` is the other allele. Both are upper-case A, C, G and T only, non-empty, and
  differ.

A 0.4.0 release's Reference Assembly is GRCh38, the one assembly a Byte Genome exists
for; a build on any other writes no 0.4.0 release. Cross-Store identity is
`(reference_assembly, CPRA)` between releases whose `cpra_normal_form` is equal (§2),
which every join checks (`require_joinable`, §21.2).

**The normal form** is VCF's (ADR 0108 §2), as `bcftools norm -f <GRCh38> -m-any -c e`
writes it, and it holds for SNVs, substitutions and indels alike:

1. The alleles are upper-cased, stripped of whitespace and checked against A/C/G/T, as
   an ALID's are (§4.1).
2. **Shared bases are trimmed**: shared trailing bases first, then shared leading bases,
   each allele keeping at least one base, the position moving with the leading ones
   (`ogquery.cpra.trim_alleles`, `keep=1`). An equal-length substitution is trimmed
   too: `1:100:CC:TC` is the SNV `1:100:C:T`, and `1:100:GCA:GTA` is `1:101:C:T`.
3. **An indel** (alleles of two lengths) is then shifted left while the base before it
   equals its moved sequence's last base, taking that base as its new padding base, and
   trimmed of shared leading bases down to one (`ogquery.cpra.normalise_indel`). VCF's
   padding base is kept.
4. REF is written first.

The one owner is `ogquery.cpra.to_cpra` (ogquery ADR 0003), which forms a CPRA from
(chrom, pos, two alleles, which one the source declares the reference, if any) against
a `ReferenceSequence`. The engine forms no CPRA of its own: every builder, Reference
Completion's panel keys, Variant Reference extraction, the alignment tool (#518) and the
LD import (#462) call it, so a CPRA spelt anywhere is the CPRA a Store holds.

**Normal by shape.** A CPRA is *normal by shape* when it is well-formed (above) and
`trim_alleles(pos, REF, ALT)` returns it unchanged: REF's last base differs from ALT's,
and where both alleles are longer than one base their first bases differ too. This is
reference-free and necessary, not sufficient: whether an indel is left-shifted, and
whether REF is the genome's, needs the Byte Genome.

**How REF is settled.** A source site is (source assembly, chromosome, position, its two
alleles, and which one the source declares the reference, if it declares one): GWAS-VCF's
`REF`, FinnGen's `ref`, harmonised GWAS-SSF's `hm_code` 10/11 layout (§4.1), a
`ref_alt_effect_is_alt` Column Map's `ref`. A source that names only an effect and an
other allele declares none. Each site is settled once, as follows, and a site that names
no CPRA is dropped: every row of it, in every Analysis, is dropped and counted under the
one Admission reason the table gives (ADR 0072, rule set `admission/17`, and from #540
`admission/18`, which keeps the lifted SNV the table's sixth row names). The table's
last row (#543) drops a lifted site that does name a CPRA, once that CPRA is settled.
A row of a native (GRCh38) site its own declaration dropped is dropped so, under that
reason, whether or not another source's spelling of its Routing Key (its alleles in
another case) was placed (#554): what an Analysis keeps never depends on the Analyses it
is built with. Lifted spellings can disagree: where two hg19 sources' case-variant
spellings of one key lift to one CPRA, and `lift_rsid_disagrees` drops one by its own
rsid while the other admits the same declaration, the build is refused ("conflicting
verdicts after case folding"), never routes one spelling's rows by the other's verdict.

| site | what is done | dropped as |
|---|---|---|
| on a contig other than the 25 primary ones (`chrUn_…`, an alt or random contig), in a source already on GRCh38 | not formed: no CPRA names it (`to_cpra` raises `ContigNotHeld` for it, so the caller judges this first). A lift onto such a contig is `lift_off_primary` (§4.1), as before | `contig_not_primary` |
| alleles of one length, REF declared | the whole declared REF is compared with GRCh38's span at `pos`, untrimmed, and only then is the pair trimmed (2) (ADR 0108 §3: nothing is kept unchecked). `CC`/`TC` with `CC` declared, at a genome `CA`, is a mismatch, though its trimmed SNV `C`/`T` would match | `ref_mismatch`, where they differ |
| alleles of one length, none declared | trimmed (2) first (ADR 0108 §2, ruling 9); the allele equal to GRCh38's span at the trimmed position is REF, the other ALT | `allele_not_reference`, where neither is |
| an indel, REF declared | the declared REF is compared with GRCh38's span, then the indel is normalised (3) | `indel_reference_mismatch`, where they differ |
| an indel, none declared | not formed: the genome alone orients 6–14% of them (ADR 0108 §5) | `indel_reference_undeclared`, or the GWAS-SSF layout's own reason (§4.1) |
| a lifted SNV whose declared REF, projected, GRCh38 does not carry at the projected position, but whose other allele, projected, it does | formed with REF taken from GRCh38: the source's other allele is REF and its declared REF is ALT, exactly as for a site declaring the other allele, so its statistics are signed for that ALT as any native row's are (§5). Its rows are admitted and counted `lift_reference_changed` (§4.1), not dropped (ADR 0108 ruling 2's note: the owner's ruling of 1 Dec 2026, #540) | — |
| a lifted site of any shape, SNV, substitution or indel, whose declared REF, projected, GRCh38 does not carry at the projected position, except the SNV above | not formed (ADR 0108 §3, and ruling 2, which extends the indel's check to SNVs and substitutions): an SNV GRCh38 carries neither allele of, and a substitution or indel even where GRCh38 carries its other allele | `lift_reference_mismatch` |
| a span holding a base other than A, C, G or T, or leaving its contig | not formed | `allele_not_reference`, after the `in_assembly_gap` and `past_contig_end` rules (§4.1) have taken their rows |
| a lifted site that forms a CPRA, whose source rsid dbSNP places `LIFT_RSID_DISAGREES_BP` (100,000) bases or more from that CPRA's position, or only on other chromosomes (below) | formed, then dropped: its statistics may sit at the wrong locus (#543, the owner's ruling of 2 Dec 2026) | `lift_rsid_disagrees` |

- **Never complemented** (ADR 0108 §4, ruling 8). A site whose alleles match GRCh38
  only by complement, A/G at a genome T, is dropped as `allele_not_reference`: it may be
  a forward-strand multi-allelic site, not a reverse-strand report. A palindromic SNV
  (A/T, C/G) whose alleles include the genome's base takes REF from it; whether its
  effect allele is on the forward strand stays the EAF orientation check's question
  (§9.1).
- **The five reasons are new in `admission/17`**, appended after `past_contig_end` in
  this order, `ref_mismatch`, `allele_not_reference`, `indel_reference_mismatch`,
  `lift_reference_mismatch`, `contig_not_primary`, since a reason's code is its
  position. Each is logged by source key, not only counted. `to_cpra`'s statuses map
  onto the table's rows: `ref_mismatch` is the `ref_mismatch`,
  `indel_reference_mismatch` or `lift_reference_mismatch` row by the site's shape and
  whether it was lifted; `allele_not_reference` and `off_sequence` are the
  `allele_not_reference` rows; `indel_unresolved` is the undeclared-indel row.
- **A lifted site** is projected first (§4.1, ADR 0108 §3: a substitution or an indel by
  its span, its alleles reverse-complemented on a reverse-strand block, an indel
  re-anchored on GRCh38), and is then settled by the table at its projected position.
- **A lifted SNV whose REF changed between assemblies** (#540, rule set `admission/18`:
  `admission/17`'s reasons, in their positions, but it admits these rows and counts
  them, so the version moved, ADR 0072) is kept. hg19 and GRCh38
  disagree on the reference base at about 0.23% of a UK Biobank Analysis's sites; the
  variant is the same, and dropping it lost observed signal (an observed z of 6.6 at
  HNF1B imputed as 5.16). Its `source_cpra` follows the rule for any lifted row: the
  source locus with the allele whose projection is REF first, here the source's declared
  ALT. **A build refuses** a `lift_reference_mismatch` SNV whose GRCh38 base, read from
  the Byte Genome, is either of its alleles (`LiftMismatchCarriesAllele`): such a site
  is kept by this table, so a build that drops it is wrong, and fails rather than lose
  its rows in silence.
- **A GWAS-SSF row its harmoniser placed nowhere** (#542, the owner's ruling of 1 Dec
  2026, part of rule set `admission/18`): a row whose `hm_code` is 14, 15 or 16 (§4.1)
  of a GRCh38 source is read at its main-column position, its *unplaced sighting*; a
  source on any other assembly drops its own such rows as `hm_unplaced`, as before. Such
  a row never changes another row's route, admission or value, nor whether the build
  succeeds; where there is doubt, it is dropped. It takes no part in the site union, so
  in no lift, lift collision or both-assembly drop, and it is settled only once ordinary
  routing is final, against the Byte Genome and the build's dbSNP table (`--dbsnp`, §2)
  alone. Its Routing Key routes it only where the CPRA its position forms (settled as an
  undeclared sighting's) is one dbSNP names, and either no ordinary sighting reached the
  key, or every ordinary declaration that did routes it, none dropping it, to that same
  CPRA with the same flip, and the unplaced rows share that entry. A key of their own
  that a version-2 Variant Reference freezes to another CPRA or flip routes none of
  them, where an ordinary row's would refuse the build. A GRCh37 position that lands on
  a GRCh38 base matching one allele is not enough, since a quarter or more of SNVs would
  pass by chance. Each row is then judged on its own rsid, never another Analysis's: one
  whose rsid cell is empty is kept; one whose cell names no rs identifier dbSNP could
  hold (`RS16`, a bare `16`) is dropped; one that carries an rsid is kept only where it
  is dbSNP's for that CPRA, which is the rsid dbSNP names it by, an rsid dbSNP merged
  into that one, or one of the rsids `disputes.tsv.gz` lists at that CPRA (chosen or
  dropped there; the check is per CPRA, as ADR 0110 §1's rule is). Within an Analysis, a
  row at a CPRA where an ordinary row of that Analysis is placed is dropped before
  duplicates resolve, so it is never that row's duplicate; between two such rows the
  duplicate rule is the usual one. Each kept row is counted `hm_unplaced_verified`
  (§4.1); every other is dropped as `hm_unplaced`, as before. A kept row is otherwise
  any row: Association Admission judges it, and it is signed for ALT (§5). A Ragged
  build still drops every such row: its SSF Stores have no source in this layout.
- **A lifted site whose source rsid dbSNP places far away** (#543, the owner's ruling
  of 2 Dec 2026, part of rule set `admission/18`, whose reasons it appends after
  `contig_not_primary`) is dropped as `lift_rsid_disagrees`. The chain and dbSNP's own
  remapping sometimes disagree: of a 78-row sample of such sites checked against NCBI,
  half were a wrong lift and a tenth a segmental duplication. Once a lifted site's CPRA
  is settled by the table above, the rsid its source carries is looked up in the build's
  dbSNP table (`--dbsnp`, §2). dbSNP *places* that rsid at each CPRA the table names by
  it, each CPRA `disputes.tsv.gz` lists it at (chosen or dropped there), and, for an
  rsid merged away, each place of the rsid it was merged into. The nearest place
  decides: the site is dropped where that place is on the site's chromosome and
  `LIFT_RSID_DISAGREES_BP` = 100,000 bases or more from the CPRA's position, or where
  every place is on another chromosome. Nothing else drops it: an rsid dbSNP places
  nowhere (not held, or merged into one that names nothing); no rsid, or a cell naming
  no rs identifier dbSNP could hold (`RS16`, a bare `16`); an rsid placed at the site's
  own position, whatever its alleles there (the owner: such rows are this table's to
  settle); and any place nearer than the threshold, which is local lift or position
  noise. A source already on GRCh38 is never asked, and a build without a dbSNP table
  (a 0.3.0 build) has no such rule. A Dense or Hybrid build settles each site once, on
  the union (above), so it judges the site by one rsid, the one given by the
  first-ranked hg19 source that names it (manifest order; Pass 1 keeps it for the site,
  `SiteNames.lifted`), and every row of the site follows that verdict, whatever rsid a
  later source gave; a Ragged SSF or BESD build asks with each row's own rsid
  (or `.esi` SNP ID), so of two Analyses reporting one site with different rsids, one
  row can be dropped and the other kept. Every row of a dropped site, or the dropped
  row, is counted `lift_rsid_disagrees`, per Analysis or, in a BESD build, per probe.
  The threshold is `opengwasdb.variants.routing.lift_rsid.LIFT_RSID_DISAGREES_BP`.

**Once per site, on the union.** A build settles REF once per distinct source site, on
the union of sites it already forms (Pass 1's union, a Variant Reference's routing, a
Ragged build's admitted rows), never per source row, so two rows of one site cannot be
settled two ways. An SNV's REF is one index into the Byte Genome (`ByteGenome.bases`);
each distinct indel is normalised once. The verdict, and whether the site's effect
allele is ALT, ride on the site's routing entry, so Pass 2 stays one pass (§5).

**Spellings that meet.** Two source sites that form one CPRA, `1:100:A:G` and
`1:100:G:A`, or one indel spelt at two places in a repeat, are one variant: their rows
meet at one (variant, Analysis) and are resolved by Association Admission's duplicate
rule (agreeing rows collapse, conflicting rows are dropped; ADR 0072). The lift-collision
rule (#325, §4.1) is judged on the lift's placement, before normalisation: two lifted
source loci the chain places at one position with one allele pair collide, and every row
of both is dropped; two placed apart that normalise to one CPRA are two spellings of one
indel, and meet as above.

**Names.** Every 0.4.0 name that said ALID says CPRA (§21.5 lists each rename):

- the Variant Table's columns are, in this order, `#chromosome`, `position`,
  `variant_index`, `ref`, `alt`, `cpra`, `rsid` and `source_cpra`, and its rows are
  sorted by chromosome (the canonical order), position, REF, ALT (bytewise), then
  `variant_index`. Every 0.4.0 answer that gives a variant's columns gives them in this
  order (§19);
- the CPRA sidecar is `variant_cpra_utf8.npy`, `variant_cpra_offsets.npy`,
  `variant_cpra_keys.npy` and `variant_cpra_order.npy`, laid out as 0.3.0's ALID sidecar
  is, with CPRA for ALID in every rule (§4.1);
- the `source_cpra` sidecar is `variant_source_cpra_state.npy`,
  `variant_source_cpra_utf8.npy` and `variant_source_cpra_offsets.npy`, laid out as
  0.3.0's `source_alid` sidecar is (§4.1);
- the position sidecar keeps its names.

**REF and ALT are parsed from the CPRA**, never stored apart: a row's REF and ALT are
its CPRA's third and fourth fields, read from the CPRA sidecar, as a 0.3.0 row's alleles
are its ALID's. A CPRA is stored whole, however long; a 0.4.0 release never hashes one
(§4.1's hashed long-allele identifiers do not apply). The table's `ref` and `alt`
columns are a convenience restating them, checked by `variant_table.cpra_sidecar`
(§20.0a).

**`source_cpra`.** A row a source observed on GRCh38 has its own CPRA as its
`source_cpra` (state 1), whatever spelling, order or position its source used: the
spelling is settled, and a CPRA is what is compared. A lifted row's is the source's
locus on the source's assembly, `chrom:pos:R:A`: the source's position, and its alleles
as the source spelt them (upper-cased, not trimmed or shifted), first the one whose
projection is the CPRA's REF. It is not normalised against the source's assembly, which
no build reads, so it is not a CPRA of that assembly and nothing joins on it as one. A
lifted row that several placements reached takes the first in `(rank, site)` order. A
row no source observed (Reference Completion's panel rows; a Variant Reference row no
source reached, #261), or one two lifted loci collided onto, has none: state 0 in the
sidecar, `.` in the Variant Table and a resolved row, `None` in `variants_table()`, as
0.3.0's `source_alid` (§4.1).

**rsids** (issue #524, [ADR 0110](../adr/0110-rsids-come-from-dbsnp-joined-on-the-cpra.md)).
A 0.4.0 release names each variant by the rsid **dbSNP** gives its CPRA, and by no
other. It replaces 0.3.0's harvest of the sources' names and its 24-byte string index
(§1, §4.1), which stand for 0.3.0 alone.

- **The join.** A build joins each variant's CPRA, exactly, to one dbSNP release: the
  table `opengwasdb derive-dbsnp-rsids` derives from dbSNP's GRCh38 VCF and its
  `refsnp-merged.json.bz2`, given by `--dbsnp PATH` (`opengwasdb.variants.dbsnp` is the
  one owner of the join). The table has one row per dbSNP (site, ALT) on the 25 primary
  contigs, each CPRA formed by `to_cpra` with dbSNP's REF declared, against the Byte
  Genome, so a CPRA dbSNP spells another way (a multi-allelic record's shared padding,
  a delins's padding base) meets the Store's CPRA. A variant whose CPRA the table holds
  takes its rsid; one it does not hold has **no rsid**. A source's name (a GWAS-VCF
  `ID`, a Column Map's `rsid`, FinnGen's `rsids`) and a Variant Reference's are never
  read for it: one rule, and no name that is not dbSNP's.
- **A dispute.** A CPRA dbSNP gives two or more current rsids is named by the
  **lowest** rs number (ADR 0110 §1, amended 1 Dec 2026). The others are dropped at
  that CPRA: they are not aliases, and an rsid query finds nothing for them. The rule
  is per CPRA, so an rsid dropped at one CPRA still names any other CPRA it alone
  names. The table lists every dispute in `disputes.tsv.gz`, one line per CPRA: the
  CPRA, its rsids sorted and comma-joined, and the one chosen; `provenance.json`
  counts them (`disputes.resolved`, the CPRAs, and `disputes.rsids_dropped`, summed
  per CPRA). Such a table declares `opengwasdb-dbsnp-rsids` **format version 2**; a
  version-1 table (`cpra-rsids-v3` and before) withheld a dispute, naming no variant at
  the CPRA. A reader refuses a version-2 table that lists a CPRA twice, or a dispute
  with fewer than two distinct rsids, no chosen rsid, or one other than the numeric
  least of those listed, and a lookup of a listed CPRA for which the table holds any
  rsid but the chosen one. A merged rsid whose current rsid is a dropped duplicate
  follows that rsid: it finds the CPRA the rsid alone names or wins in another
  dispute, or nothing; it is never moved to the rsid that won (ADR 0110 §3).
- **The table is verified once, at derivation (#536).** `derive-dbsnp-rsids` scans the
  table's order once (keys rising strictly, offsets non-falling, no rs0), then records in
  `provenance.json` each file's size, mtime in nanoseconds and SHA-256 (`outputs`) and
  `order_verified`, naming the engine version that scanned it. These fields are additive:
  the table stays format version 2. A table with `order_verified` MUST carry `bytes`,
  `mtime_ns` and `sha256` for every file in `outputs`, and is refused, naming the file and
  the missing key, if one lacks any. On each open a reader MUST compare every recorded
  file's size and mtime with the file's, using one comparison shared by every path (the
  open, a checkpoint, a resume, a splice and its proof, `validate-reference`), and MUST
  refuse, naming the file, on any difference; it skips the order scan, and a checkpoint (a completion's, a Hybrid
  build's) or a splice pins the recorded SHA-256s instead of hashing the files, still
  hashing `provenance.json`, so a different table at the same path differs. A table
  without `order_verified` (`cpra-rsids-v4`, derived before #536) opens, with a warning
  to derive it again, after the full order scan, and its files are hashed as before. A
  table without a readable `provenance.json` is refused. `opengwasdb validate-reference
  --dbsnp DIR [--workers N]` re-hashes every file (`--workers` files at once, default 8),
  compares size and mtime, and re-runs the order scan, writing nothing; a finding never
  stops the others, and it exits 1 listing every one.
  **Residual risk:** an edit that preserves a file's size and mtime goes undetected by an
  open, a checkpoint or a splice until `validate-reference` runs, and a table copied
  without its mtimes is refused (copy with `cp -p`). A splice's receipt check
  (`_require_declared_outputs`) therefore confirms the declared file set and the recorded
  size and mtime, not the bytes. Derived tables are kept read-only (`chmod -R a-w`), and
  `validate-reference` is run after any copy. The Byte Genome's own check (~4 s) lives in
  ogquery and is unchanged.
- **One dbSNP release per release.** Every build that writes 0.4.0, and every
  `complete-*`, MUST be given the table, and MUST refuse to run without it before
  reading a source, naming the option. Each MUST refuse a table whose provenance names
  a sequence digest other than the Byte Genome's (§2), naming both. A Reference
  Completion MUST refuse a table whose dbSNP files' SHA-256s are not its source's
  `provenance.dbsnp`'s, so every row of a release is named from one dbSNP release.
  Every build MUST refuse a table whose format version is not the integer 2, naming
  the version found and the one required; a Reference Completion, a Hybrid Increment
  and a splice MUST refuse a table whose format version is not the one their source's
  `provenance.dbsnp.table.format_version` records, and a source that records none, so
  no release is named by two rules (ADR 0110 §1, #541).

**The rsid index** gives each named row by its rs number, as an integer (`rs1235` is
1235). Two files, always both, one-dimensional arrays of one length, which MAY be zero:

| File | dtype | Holds |
|---|---|---|
| `variant_rsid_index.npy` | `<u4` (uint32) | one rs number per named row, non-decreasing |
| `variant_rsid_index_rows.npy` | `<i4` (int32) | each entry's Store-local Variant Index; rising among the entries of one rs number |

Every row that has an rsid is in the index exactly once, and a row that has none is
not. The index is the one record of a row's rsid: the Variant Table's `rsid` column,
`variants_table()` and resolved rows give it as `rsN`, and a row the index does not
name as `.` (`None` in `variants_table()`); a reader inverts the index to name rows as
0.3.0's reader does (§4.1). One rsid MAY name several rows, a multi-allelic site's, and
§4.1's two contracts for that hold. The width is uint32 (ADR 0110): dbSNP 157's largest
rs number, 2,552,305,714, is 59% of uint32's 4,294,967,295. A larger rs number is
refused when the table is derived (`RsidTooWide`), never truncated; widening the index
is a format change.

**The alias index** lets an rsid dbSNP has merged find its variant. Two files, always
both, one-dimensional arrays of one length, which MAY be zero:

| File | dtype | Holds |
|---|---|---|
| `variant_rsid_alias_merged.npy` | `<u4` | merged rs numbers, each at least 1, strictly rising |
| `variant_rsid_alias_current.npy` | `<u4` | each one's current rs number, at least 1 |

The pairs are dbSNP's merged → current pairs, each merge chain followed to the rsid it
ends at (`a → b → c` is held as `a → c` and `b → c`; a chain that branches, cycles or
passes through a record naming other than one target, or naming rs0, is refused when the
table is derived; a chain of any length that ends is followed to its end; ADR 0110), kept
exactly where the current rsid is in this release's rsid
index. No merged rs number is itself in the rsid index: dbSNP's VCF names it live, so it
is a name, and the table drops the pair.

**An rsid query.** An identifier that is not a CPRA is an rsid when it is `rs` and a
decimal number with no leading zero, as dbSNP spells one; any other is refused as
`MalformedIdentity`, naming it. An rsid is looked up by integer, never by string:

1. One binary search of `variant_rsid_index.npy`. Where it finds the number, the
   answer is its rows.
2. Otherwise one binary search of `variant_rsid_alias_merged.npy`. Where it finds the
   number, its current rs number is searched in the rsid index (which, by
   `variant_table.rsid_alias_index`, holds it) and the answer is that number's rows,
   **with the translation reported**.
3. Otherwise there is no row, and a `VariantMiss` of reason `rsid_absent` (below). A number
   past uint32's range is absent.

A translation is reported as an `RsidAlias` record of three fields: `identifier` (`str`,
as asked), `rsid` (`str`, `rsM`, the current rsid answered) and `release_id` (`str`).
An `Associations` answer carries its translations as `aliases`, a tuple in the order
asked, empty when there are none. `variants()` issues each as an `RsidAliasWarning`, a
`UserWarning` subclass holding the record as `alias`, through `warnings.warn` and the
log. The CLI's resolved output prints each to stderr, one line naming its three fields;
`query --format json` keeps §19's stdout, the array of associations, and prints each to
stderr as one JSON object, `{"kind": "rsid_alias", "identifier": …, "rsid": …,
"release_id": …}`, in the shape §19 gives for every 0.4.0 diagnostic. A row answered
carries its current rsid, never the merged one asked.

**`provenance.dbsnp`.** A 0.4.0 release's manifest names the dbSNP release it was named
from, as a recorded build input, as `provenance.reference_sequence` names the Byte
Genome (§2). An object of exactly seven keys, none `null`:

| Key | Holds |
|---|---|
| `build` | string: dbSNP's build, its VCF header's `##dbSNP_BUILD_ID` (`"157"`) |
| `reference` | string: its VCF header's `##reference` (`"GRCh38.p14"`) |
| `vcf` | object: `name` (the file's name, `"GCF_000001405.40.gz"`), `bytes` (integer), `md5` and `sha256` (lower-case hex) |
| `merged` | object: the same four keys for `refsnp-merged.json.bz2` |
| `table` | object: `format` (`"opengwasdb-dbsnp-rsids"`), `format_version` (integer, `1` or `2`: the table the release was named from) and `sequence_digest`, equal to `cpra_normal_form.sequence.digest` |
| `variants` | object: `named`, `absent` and `disputed`, integers of at least `0`; `named` is the rsid index's length. **`table.format_version` selects what `disputed` counts.** Under `1`, the variants a dispute left unnamed, so `named + absent + disputed` is the release's variant count. Under `2`, the variants named by the lowest of several rsids dbSNP gives their CPRA, a subset of `named`, so `named + absent` is the variant count and `disputed` is at most `named` |
| `aliases` | integer: the alias index's length |

A Hybrid declares it in its root manifest; its Dense Component, which carries no
Variant Table (§16), declares none.

**A Variant Reference** for a 0.4.0 build is declared `#opengwasdb-variant-reference`,
a tab, `2`: every key in it is a CPRA. An artifact's columns are version 1's with
`alid` as `cpra` and `a1`, `a2` as `ref`, `alt`, and no `rsid` column, since a 0.4.0
build names its variants from dbSNP (above); its
`reoriented_keys` lists the routed source keys whose statistics, as their source signs
them, are for the CPRA's REF, so a build routed by it flips them (§5). A reader refuses
a version-2 key that is not normal by shape, naming its row. A 0.4.0 build
refuses a version-1 input and an undeclared one, SNV-only lists and Store Variant Tables
of earlier releases included, since their SNV keys are sorted, not REF:ALT; a 0.3
build refuses version 2 as an unsupported version (§4.1).

`convert-variant-reference SOURCE OUTPUT --byte-genome PATH` converts a version-1
(reference-first) list to a version-2 plain list: each key is spelt as a CPRA on
the Byte Genome, declaring an indel's first allele REF as version 1 does and taking
an equal-length key's REF from the genome, so a sorted SNV is respelt REF first and
an indel left-aligned. Two keys onto one CPRA merge (a repeated key is a merge, reason `duplicate_key`; two
spellings, `multiple_keys_one_cpra`) and a key the genome refuses, an off-primary contig
included (`contig_not_held`), is refused; every row read is kept, merged or refused, and the
converter checks that before it publishes. Each is listed, with its reason, in `OUTPUT.dispositions.tsv`, and none is
dropped silently. `OUTPUT.json` records the input and Byte Genome identities, the
counts (read, kept, respelt, merged, refused by status, per chromosome), the engine
and ogquery versions, wall time and peak RSS. The list is published only after it
reads back and passes the axis check below. The list, its `.json` and its dispositions
are published together or not at all, and an existing file of the three is never
replaced. The output name MUST end in `.gz`, as the readers open by suffix. An input whose
rows are all refused fails, and the dispositions are still written beside the would-be
output.
It is not a way to recover an orientation a legacy sorted list lost: only a version-1
file, which declares its indels reference-first, converts.

`extract-variant-reference --byte-genome PATH --dbsnp PATH` writes a version-2 artifact
from the manifest's sources; the two are required together. Extraction publishes the
completed gzip file in one replacement after every member has closed. A failed
extraction leaves any existing destination intact. Extraction and builds share the
lift and CPRA settlement, and extraction keeps and drops what a build with that dbSNP
table does: a lifted site whose source rsid dbSNP places far from its CPRA is left out
(`lift_rsid_disagrees`, #543), and a key that only rows its harmoniser placed nowhere
reached is routed to its own CPRA where that checks out against dbSNP (#542, §4.1),
so the artifact's CPRAs are the axis such a build would store. The artifact names the
table on the line after its marker: `#dbsnp`, a tab, and the table's naming identity
(`build`, `reference`, `table`, `vcf_sha256`, `merged_sha256`, as a Hybrid's build
inputs record it) as one JSON object. A 0.4.0 build given an artifact refuses it,
before it reads a source, unless the artifact names exactly the build's own table:
one extracted against another table, or against none (an artifact written before the
line, or without it), would leave a CPRA on the axis with no association, or lose a
row the build keeps. A plain list routes nothing and names no table.
The source `reoriented_keys` records orientation before any reader's A1 transform.
For `build-dense-vcf` and `build-hybrid`, Pass 1 settles the source sites under
their own declarations and checks that admitted routes recorded by the artifact
agree in CPRA and orientation. Pass 2 reads the association values once. A Dense
build retains the reference axis. A Hybrid uses the reference for its Dense axis
and places usable off-panel associations on the shared axis in Ragged Overflow.
With `--reference-panel` alone, a Hybrid build forms the source union and uses
that version-2 input for its Dense axis. Every retained key supplied by a
reference or panel, including an unobserved key, MUST agree exactly with
settlement against the Byte Genome with its REF declared. A build refuses
the supplied axis if any retained key fails that check.

**Queries** name a variant by rsid or by CPRA (and ranges by position, §4.1). Users
align their own tables to CPRA first, with #518's tool. On a 0.4.0 release:

- **A CPRA that is not normal by shape is refused**, with `NotNormalCpra`, a
  `VariantNormalisationError` naming `identifier` (the string asked) and `trimmed` (its
  form after `trim_alleles`) (ADR 0108 §9, item 5). One that is not well-formed is refused
  as a malformed ALID is today (`MalformedIdentity`, `UnsupportedChromosome`).
- **An identifier the release lacks gives no row**, as §19 states for every release: no
  placeholder row, no `None` value, no error.
- **No miss is bare.** Each also gives a diagnostic, which the Store Reader records as a
  `VariantMiss` (#583, ogquery 0.16): `swapped_alleles`, `indel_absent`, `position_absent`,
  `cpra_absent` or `rsid_absent`. A `VariantMiss` record has six fields: `identifier` (`str`,
  as asked); `release_id` (`str`); `reason` (`str`, one of the five, below); `cpra` (`str` or
  `None`); `variant_index` (`int` or `None`); and `cpra_normal_form` (the release's
  `CpraNormalForm`, §21.2).
  - `swapped_alleles`: an absent SNV or substitution CPRA `chrom:pos:A:B` where
    `chrom:pos:B:A` names a row. `cpra` is that row's CPRA and `variant_index` its index:
    the query's REF is not the genome's, which is what an ALID written REF-second looks
    like.
  - `indel_absent`: an absent indel CPRA. `cpra` and `variant_index` are `None`;
    `cpra_normal_form` says which normal form the release spells indels in. An indel's
    swapped spelling is not looked up: it is the other indel (an insertion for a
    deletion), which can be real at a repeat (§4.1).
  - `position_absent`: an absent SNV or substitution CPRA whose swap names no row either,
    where the release holds no variant at its chromosome and position (the position
    sidecar, §4). `cpra` and `variant_index` are `None`. The position asked is not one the
    release holds: a position written in another build, or a site the release dropped.
  - `cpra_absent`: the same, where the release holds a variant at that chromosome and
    position, but none with these alleles in either order. `cpra` and `variant_index` are
    `None`: the alleles asked are not among the site's.
  - `rsid_absent`: an rsID in neither the rsid index nor the alias index. It is dbSNP's
    unknown rsid, one at a site the release does not hold (dropped, or moved by a lift), or
    one the release withheld as disputed; the release cannot say which. `cpra` and
    `variant_index` are `None`. An rsid the shared axis indexes but the Dense Component of a
    Hybrid does not hold is answered at the root, so it is no miss.

  An `Associations` answer carries its misses' diagnostics as `misses`, a tuple in the
  order asked, empty when there are none. `variants()` keeps its `dict` answer (§19) and
  issues each as a `VariantMissWarning`, a `UserWarning` subclass holding the record as
  `miss`, through `warnings.warn` and the log. The CLI's resolved output prints each to
  stderr, one line naming its six fields; `query --format json` prints each to stderr as
  one JSON object of `kind` `"variant_miss"`, in the shape §19 gives.

**Reading §4.1 for 0.4.0.** §4.1 is the 0.3 series' text. Its rules hold for 0.4.0 under
these names: ALID is CPRA, `source_alid` is `source_cpra`, and each `variant_alid_*` and
`variant_source_alid_*` file is the `variant_cpra_*` or `variant_source_cpra_*` file
§21.5 maps it to. `A1` and `A2` are not renamed: every §4.1 rule that names them is one
of these, which a 0.4.0 release replaces as the right-hand column says.

| §4.1 text | from 0.4.0 |
|---|---|
| The ALID's definition: alleles not trimmed or left-aligned; one-length alleles sorted, `A1` first alphabetically; an indel's `A1` its reference allele. And the paragraph on why an indel is written reference first | the CPRA's definition and normal form (above) |
| "A signed statistic … is stored for `A1`", and an indel's for its reference allele | signed for ALT (§5): FinnGen's deletion `GGGGCC>G`, whose beta is for `G`, is stored as it stands at `1:827587:GGGGCC:G` |
| "a lift that swaps which allele is `A1` flips them", in the lift paragraphs | a lifted row is flipped exactly when its projected effect allele is REF (§5) |
| "An indel is never lifted" (`IndelLiftRefused`), and "ADR 0108's span lift … will lift indels" | indels are lifted by their span (above; ADR 0108 §3) |
| "An alt, random or unplaced contig is a chromosome, in a source already on the release's assembly"; "its alt contig is a chromosome"; a plain list "keeps an alt-contig ALID it holds" | such a site names no CPRA and is dropped as `contig_not_primary` (above); a version-2 Variant Reference holds none |
| Variant Reference version 1 and its artifact columns `alid`, `a1`, `a2`; `reoriented_keys`, "whose lift makes the other allele `A1`" | version 2 (above); `reoriented_keys` lists the keys whose statistics are for REF |
| The Variant Table "sorted by chromosome, position, effect allele, other allele", and its v0.1 column list | the Variant Table's columns and order (above) |
| The `source_alid` sidecar's value, "the ALID its source spelt it by, on the source's Reference Assembly" | `source_cpra` (above); the sidecar's layout and states are as written |
| The rsid harvest | #524's rsids (above) |
| Hashed long-allele identifiers | none: every CPRA is stored whole (above) |

Every other §4.1 rule holds for 0.4.0 as written, under those names. §4.1's text on
releases of 0.2.0 and 0.1.0 describes only those releases.

### 4.1 The ALID (0.3 series and earlier), and the build rules both keys share

In the 0.3 series and earlier, the canonical within-Store variant key is ALID:

```text
chr:pos:A1:A2
```

where:

- coordinates are on the release's declared Reference Assembly;
- chromosome labels use canonical `X`, `Y`, and `MT`; source labels `23`, `24`,
  and `25`/`26`/`M` respectively MUST be normalised to those labels before
  identity assignment (ADR 0052);
- alleles are upper-cased before identity assignment. VCF and GWAS-SSF bases
  are case-insensitive, so a lower-case base is the same base: a source
  spelling `a`/`g` and one spelling `A`/`G` name one variant, on every build
  path and in extraction (issue #360);
- alleles are **not** trimmed or left-aligned (issue #479): an indel's ALID
  spells its alleles as its source gives them, at the source's position, and
  nothing moves them. No build lifts an indel: every lift refuses a batch that
  holds one (`IndelLiftRefused`, below) until ADR 0108 §3's span lift is
  built. The same indel spelt at another position in a repeat, or with extra
  shared bases (`CA`/`CAA` for `C`/`CA`), is another ALID, in one Store and
  across Stores, and nothing reports it. This section said otherwise until
  #479; no format has trimmed or left-aligned;
- where the two alleles are one length — an SNV, or a substitution of several
  bases — `A1` is alphabetically first and `A2` the other allele;
- where their lengths differ — an indel — `A1` is the **reference allele** and
  `A2` the alternate (format `0.2.2`, issue #381, ADR 0079).

An indel is written reference first because a sorted ALID cannot tell an
insertion from the deletion of the same sequence. At a repeat both are real:
FinnGen R13 BMI_IRN reports `1:827587` `G>GGGGCC` (alt frequency 0.83%) and
`GGGGCC>G` (0.05%), which a sorted ALID spelt both `1:827587:G:GGGGCC`; they
are `1:827587:G:GGGGCC` and `1:827587:GGGGCC:G`. An insertion's ALID is
unchanged, since an anchored indel's shorter allele sorts first; a deletion's
is reversed. The reference allele is the one the source declares: GWAS-VCF's
`REF`, FinnGen's `ref`, a `ref_alt_effect_is_alt` Column Map's `ref`. A lifted
source's indel is not stored: the lift refuses it (below), so every stored indel
was declared on the release's assembly. A genome reference sequence would not
settle it: where the genome reads `GGGGCC`, both readings fit it.

A signed statistic is oriented on the same upper-cased alleles: it is stored
for `A1`, so a source allele pair `a`/`G` whose effect allele is `G` is
negated, as `A`/`G` would be, and an indel's statistic is signed for its
reference allele: FinnGen's deletion `GGGGCC>G`, whose beta is for `G`, is
stored negated at `1:827587:GGGGCC:G`. A source's own spelling survives only as
provenance — a Variant Reference's source keys — and in the rsid harvest
below, which compares the names a site's spellings carry.

A source row whose chromosome is missing (an empty cell, `.`, `NA`) or whose
allele, upper-cased, holds a character other than A, C, G or T names no ALID,
and neither does an indel whose source declares no reference allele. Every
builder drops such a row, and logs it in the build's Admission record as
`chromosome_missing`, `allele_invalid` or `indel_reference_undeclared` (issues
#365 and #381, ADR 0072). A source declares no reference when it names an
effect and an other allele: a BESD `.esi`, a `build-dense` association TSV,
and an `effect_and_other` or `ref_alt_and_effect_allele` Column Map. Its SNVs
and substitutions are stored as before.

GWAS-SSF declares the reference row by row, by its layout, which the reader
tells from the header (ADR 0079):
- where the harmonised alleles are the main columns, beside `hm_code`, a row
  whose code is 10 or 11 declares its `other_allele` the reference, and an
  indel on a row of any other code is dropped as `indel_ssf_hm_code`;
- where the study's alleles are the main columns and the harmonised ones are
  `hm_other_allele`/`hm_effect_allele`, every indel is dropped as
  `indel_ssf_hm_columns`, and so is every row whose `hm_code` is 14, 15 or 16,
  as `hm_unplaced` (below), except one a 0.4.0 build finds checks out against
  dbSNP (§4.0, #542);
- where the file carries no harmoniser column, every indel is dropped as
  `indel_ssf_unharmonised`;
- a file with any other mix of harmoniser columns is refused.

The Admission record counts, per Analysis, the indel rows a harmoniser code kept
(`indel_rows_kept_by_hm_code`, rows read before duplicates are resolved) beside
each reason's drops. A 0.4.0 build's record also counts, per Analysis, the rows it
admitted at a lifted SNV whose REF it took from GRCh38 (`lift_reference_changed`, §4.0,
#540): rows of a source that declares REF, routed to the site's CPRA, before
duplicates are resolved, which is the population `lift_reference_mismatch` counted
them in before. It counts rows, not stored cells: two rows of one Analysis that
conflict at such a CPRA count two, and are then both dropped as `duplicate_conflicting`,
leaving no cell. The count is the record's, not the manifest's: `provenance.admission`
holds the rule set's drops only. An `admission/17` record has no such count, and reads
back as unrecorded, never as 0; no `admission/18` summary is written from its parts,
and a Hybrid checkpoint of format 9 holding them is refused at resume (ADR 0053). So,
likewise, does `hm_unplaced_verified` (#542): the rows a 0.4.0 Dense or Hybrid build
admitted whose `hm_code` is 14, 15 or 16 because their raw position checked out against
dbSNP (§4.0), counted the same way. A part written before #542 has none, and no
`admission/18` summary is written from it. A lifted site dropped because dbSNP places
its source rsid far away is a drop, counted under `lift_rsid_disagrees` (§4.0, #543)
with every other reason, so `provenance.admission.dropped` holds it: an `admission/18`
declaration without that key was written before #543 and is refused (§20.0a), and a
Hybrid checkpoint of format 11 is refused at resume (ADR 0053). An LD Reference Panel
places its indels by a `REF` column, or by an indel-reference table settled by
GRCh38 evidence, and places none where it has neither (§13). An alt, random or
unplaced contig is a chromosome, in a source already on the release's assembly.
A lift onto one is not (below).

A Store Release of `format_version` `0.2.0` or `0.1.0` sorts an indel's two
alleles too, and is read as it was written: nothing rewrites its ALIDs. In such
a Store a deletion is spelt like the insertion of the same sequence, and its
statistic is signed for the alphabetically first allele. A source-fidelity
check (`validate --source`) spells the source's indels the same way when it
reads one.

A Store holds the primary assembly's contigs: `1`–`22`, `X`, `Y` and `MT` (their
numeric aliases and a `chr` prefix are the same contigs). A lift that places a
source variant on any other contig, an alt, random or unplaced one such as
`11_KI270927v1_alt`, does not place it: every builder drops the variant's rows
from the Analyses that declare it, and logs and counts them in the Admission
record, per Analysis, as `lift_off_primary` (#376, ADR 0072). A source already on
the release's assembly is unchanged: its alt contig is a chromosome. A Variant
Reference's extraction drops such a site too, so the reference holds no ALID that
only a lift reaches, and logs how many. A build routed by a reference lifts the rows
the reference does not hold, as the Hybrid fold lifts its off-reference keys, and
counts those the chain places off the primary assembly as `lift_off_primary` and
not `off_axis`; a reference extracted before #376 may still route a lifted row
onto an alt contig, and the build drops that row and its ALID, and counts the row
the same way. The release records the lift by `source_alid`, which `validate`
judges (`variant_table.lifted_contig`, §20.0): it names the contig a lifted
variant came from, and a row whose `source_alid` was blanked by a collision (a release
built before #325) is not judged, so a release can be checked for the drop only where that column survives. A
plain ALID list, or another Store's variant table, used as a Variant Reference
records no source keys: the build keeps an alt-contig ALID it holds, as a GRCh38
source's variant, and its row stays empty in the release, which
`variant_table.lifted_contig` passes because the row's `source_alid` is the ALID itself.
A release rebuilt from a published axis therefore holds the axis's alt-contig
variants, with no associations, until the axis is rebuilt from the sources.

**A lift collision drops every lifted source it reaches (#325).** Two source loci, each a
source `(chromosome, position)`, that a lift puts on one ALID are a collision: a chain
is not injective, and one hg19 position can map onto the hg38 position of another, on
either strand. A build MUST drop every lifted source variant of such an ALID from every axis
it builds and MUST NOT merge one source's statistics, rsID or `source_alid` with another's,
nor keep one of them on the ALID by order of reading, since which one owns it is not
knowable from the chain. The ALID is not stored on their account. One locus's alleles
reported either way round (`A:G` and `G:A` at one position) are one variant, which the
canonical ALID already merges, and are not a collision. The rule holds the lifted group to
itself: a source already on the release's assembly that names the ALID is one variant seen
from another build, as before (§4's `source_alid` ambiguity), and keeps it. Every builder
that lifts applies the rule through the one placement (`place_sites`, which `place_union`,
the fold's off-reference lift and `build-ragged-ssf` call), and `place_sites` refuses to
return a lifted group with two loci on one ALID. A dropped site is still a lifted locus for the
both-assemblies rule: a GRCh38 source that spells its key is dropped with it, so no
dropped source's statistics route onto another row by its raw key. A build routed by
a Variant Reference records the collisions its harvest's lift finds (every such build
harvests, #258), and counts the rows of those the reference does not route. A Variant Reference
artifact is checked when it is read for routing: an ALID it routes from two or more lifted
source loci loses all of those source keys, which are dropped and recorded
as a lift collision is, and the ALID stays on the axis with no source key reaching it
(#260). A key is lifted when it is not at its ALID's own `(chromosome, position)`, since a
GRCh38 key always is; when every source of the build is hg19, every key is. The artifact
does not say which assembly spelled a key at that locus, so in a mixed manifest one that
shares its ALID with a moved key is lifted where the build's chain, reading its coordinate
as hg19, leaves it in place, and is a GRCh38 key where the chain places it elsewhere or
nowhere. An extraction made before #260 may hold such an ALID. `extract-variant-reference` applies the rule itself, held to the lifted sites, once every site of an ALID has met in its post-lift window: each lifted source of a collided ALID is left out of the artifact and returned, with its ALID and own rsID, and a lifted site the both-assemblies rule drops still collides there, as in `place_union`. The artifact records no dropped key, so a build that reads it finds the collision again by its harvest's lift, and counts those sources' rows `lift_collision`. Every build counts the rows of
a site its routing dropped in Pass 2, the Hybrid fold included: a fold never meets one of
them alone, to place it on the ALID. A reference with no source keys routes an hg19 source
through `place_union` (below), so the rule reaches it as it reaches a two-pass build. Each dropped source is recorded by both identities, in
`lift_collisions.tsv` beside the Admission record's `admission.json` (`target_alid`,
`source_key`, `rsid`, one row per source the build dropped rows of, never one it merely found colliding; the source key is spelled as its source wrote it, and the rsID is the one its own hg19 sources named it, empty where they named none, never a GRCh38 source's. The Hybrid fold's spill keeps a key upper-cased, so it takes both from what its harvest's lift recorded for that source, and refuses a site that lift did not drop; every reference is harvested, one that names its own rsIDs included, so no build records a named source with an empty rsID (#258)), and each row of it is dropped,
logged by source key and counted, per Analysis, as `lift_collision` (or, for a row of a source already on the Store's assembly that spells a dropped site's key, `lift_ambiguous`) (Admission rules
`admission/15` on, now `admission/16`; the Hybrid fold's, in its `fold` stage, which since #258 is a guard only:
every Variant Reference is harvested, so Pass 2 drops each collided row by its key and no
build is known to reach the fold's own collision check, which #257 kept, since a fold
without it would place a collided row's statistics where Pass 2 had missed it; `build-ragged-ssf`'s, in its own gate,
and counted by neither `n_unmapped` nor a manifest field). There is no `validate` rule: a Store
holds only the ALIDs that survived, and cannot say which source loci were dropped, so the
guarantee is the build's. A release built before #325 may hold such an ALID, with its
`source_alid` blank and the statistics of one source under the rsID of the other.

**A Variant Reference with no source keys lifts an hg19 source (#260).** A plain ALID
list or a Store Variant Table names hg38 ALIDs and no source coordinates, so it can route
a row by identity only where the row's own `(chromosome, position, ref, alt)` is its hg38
ALID: a GRCh38 source's. A single-pass build given one, with any hg19-declared source,
MUST NOT route that source's rows by identity, since an hg19 coordinate that is also an
ALID on the list is another locus. It routes every source site as the two-pass build
does: Pass 1 reads the sources, `place_union` lifts the hg19 group with the build's chain
and `--liftover-failure-threshold` (a failure rate above it refuses the build; below it,
each failed row is dropped and counted `off_axis`), applies the lift-collision and
both-assemblies rules, and passes GRCh38 sites through. The reference stays the axis
and decides which ALIDs exist. A site placed on an ALID the reference does not list is
handled as the two-pass build handles an off-panel variant: in `build-hybrid` it goes to
the Ragged Overflow before Pass 2 and nothing is folded, so the release is the one
`--reference-panel` with the same list builds, Ragged Overflow included; in
`build-dense-vcf` its rows are dropped and counted `off_axis`, so the release is the
two-pass release restricted to the reference's ALIDs, with each listed ALID no source
reaches stored empty. Names follow the two-pass rule (the first rsid of the sites placed
on each ALID), save that a variant the reference names takes the reference's name (#258,
below). A manifest of GRCh38 sources alone is routed by identity, as before; Pass 1 still
reads its sources, for their names and to say which ALIDs one observed, the only rows
with a `source_alid` (#261, below). A source declared under any other assembly is
refused, since neither identity nor the lift places it. There is no `validate` rule: an
hg19 row routed by identity was stored at the listed ALID with that ALID as its
`source_alid`, which is exactly what a GRCh38 source's row there looks like, and the
release records no assembly per row and keeps no source to lift again, so the
guarantee is the build's. A release built before #260 from a plain reference and an
hg19 source may hold such a row.

A GWAS Catalog row its harmoniser placed nowhere names no variant (#410). In the
layout that keeps the study's alleles in the main columns, a row whose `hm_code`
is 14 ("Required fields are not known"), 15 ("No matching variants in reference
VCF") or 16 ("Multiple matching variants in reference VCF") has `NA` in every
`hm_*` column, and its main-column position is the submitter's: on real files a
GRCh37 position never lifted, or a position on an alt or random scaffold written
under the primary chromosome's label (`1:5` was `chr4_GL000008v2_random:5`).
Every reader drops such a row, whatever its alleles, and none reads it at the
submitter's position, except for a 0.4.0 Dense or Hybrid build: it reads the row there,
flagged, and keeps it only where that position and the row's rsid check out against
dbSNP (§4.0, #542, the owner's ruling of 1 Dec 2026); of OGS-00032's two such
Analyses, genome-wide, 9,327 of 9,385 rows do. Only a Store builder counts such a
row: its Admission record logs one it drops as `hm_unplaced`, and counts one it keeps
as `hm_unplaced_verified`. `resolve`, which builds no Store, reads the metrics
projection, which leaves such rows out uncounted, as it leaves out a malformed
identity, so a resolved Analysis's totals do not include them.

A file with `hm_code` is read with every SNV on GRCh38's forward strand (ADR 0127). EBI's lift
from GRCh37 discards the strand, and where GRCh38 runs against GRCh37 (the stretches of
`opengwasdb/variants/grch38-strand-turns.tsv`) it leaves an A/T or C/G SNV's effect on the
other allele. There the reader takes such an SNV's strand from the ordinary SNVs beside it,
which codes 10 to 13 say were or were not complemented, unless the file's own frequencies
contradict them at SNVs whose rarer allele is the same in every ancestry group
(`opengwasdb/variants/grch38-turned-frequencies.tsv`). With no such SNV beside it, it takes the
strand the file's other stretches are on, except in a stretch marked `either`, which a lift can
reach on both. One whose strand nothing tells is
dropped, logged and counted as `hm_unplaced`, and so is one of code 9, 17 or 18 elsewhere. In
the `hm_*` layout, whose main columns hold the study's own alleles, an ordinary SNV of code 12
or 13 is complemented, unless its alleles are its `hm_*` ones already or it is in a region X shares with Y, where the
study's alleles are the genome's as they stand. A frequency whose
`frequency_source` cell is neither `reported` nor `source:<column>` is a panel's, looked up for
the allele as the file spells it: it tells no strand, and it is one minus itself where the
reader turns that allele, or missing where the cell has no room for that.

A Store holds no variant where its assembly has no sequence (#410). GRCh38's
assembly gaps are its runs of two or more `N`: every chromosome's first 10,000
or more bases, each centromere, the short arms of 13, 14, 15, 21 and 22. Nor does
it hold one past its contig's last base. A single `N` is not a gap: UCSC's FASTA
writes each IUPAC ambiguity code as `N`, and real variants sit on them
(`17:83128871:G:T`). The package holds the table, 786 gaps and the 25 primary
contigs' lengths, as `opengwasdb/variants/grch38-assembly-gaps.tsv`, derived from
UCSC's `hg38.fa.gz` by `scripts/derive_grch38_assembly_gaps.py`, whose header
names the FASTA's sha256. Every builder drops a row of a source on GRCh38
placed in a gap or past its contig's end, logs it, per Analysis, as
`in_assembly_gap` or `past_contig_end`, and holds its variant on no axis;
`validate` fails a release that holds one (`variant_table.assembly_gap`, §20.0).
A lifted row is judged after the lift, at the coordinate the lift placed it on,
since Admission sees its source coordinate: a lift that lands in a gap or past its
contig's end does not place the row, which is dropped, logged and counted, per
Analysis, as `in_assembly_gap` or `past_contig_end`, as a lift onto an alt contig
is counted `lift_off_primary`. The one judgement of a lift's result
(`split_lifted`) is called by every path that lifts: `place_union`, the Hybrid
fold's off-reference lift, the unmatched rows a single-pass `build-dense-vcf`
lifts to say why, `extract-variant-reference` (which leaves such a site out of the
artifact and logs how many), `build-ragged-ssf` and `build-ragged-besd`. A lift
can land there: the hg19-to-GRCh38 chain aligns 2,372 bases, in 14 runs of 9 of
its 52,571 primary-contig blocks, into gaps, and none past an end.
`variant_table.assembly_gap` stays the backstop, for a release built before this
and for a Variant Reference extracted before it, which may still route a lifted
row into a gap.

A build that lifts a source variant from another Reference Assembly MUST project
the variant onto the release's assembly using the chain block's orientation: on a
reverse-strand block the alleles are reverse-complemented before the ALID is formed
(for one base, its complement), so the stored ALID names the variant the release's
assembly carries rather than the source's allele string at a moved coordinate.
Signed statistics follow the projected alleles, so a lift that swaps which allele
is `A1` flips them (§5).

A multi-base substitution is placed by its whole span (issue #479, ADR 0108 §3):
the span must lie in one chain block, and it is stored at the span's leftmost base.
A build's lift asks the chain which block holds each end, and places the span only
when one block of one chain holds both (`span_lift.span_in_one_block`), the rule an
indel's span is placed by too (#517): two chains that meet with no gap do not make one
block. The LD import, which has only where each base landed, requires every base to
map, on one contig and one strand, each the next base along from the one before in
the strand's direction (`span_lift.span_target`): a block boundary within one chain
always breaks that run, by a source base the chain does not map or by two adjacent
bases mapped apart, so checking every base, not the two ends, holds its span to one
block. On a reverse-strand block its alleles read the other way
along, so hg19 `2:1000:AC:GT` there is stored with `GT` for `AC` and `AC` for `GT`.
A span the chain breaks or carries across a block boundary is placed nowhere, and
counts as a lift failure. The engine's build lift never lifts an indel: it refuses
any batch that holds one (`IndelLiftRefused`), naming it, because placing an indel
by its first base spells it wrongly on a reverse-strand block (729 of 1,456 such
Pan-UKB indels named a variant GRCh38 does not carry). Builds,
`extract-variant-reference` and validate's source-fidelity lift all refuse; a `.esi`
indel, which declares no reference, is left out as malformed before any lift. No
published Store holds a lifted indel. The LD import (`ld/build/importing/lift.py`)
does lift indels, by the same span rule: it places the REF allele's span within one
chain block, reverse-complements both alleles on a reverse-strand block without
re-anchoring them, and drops a row whose projected REF disagrees with GRCh38
(`allele_mismatch`); it neither trims nor left-aligns. ADR 0108's full indel
projection, under format 0.4.0, will lift indels in the engine.

A Variant Reference containing any indel MUST start with the physical line
`#opengwasdb-variant-reference<TAB>1` followed by a newline, where `<TAB>` is one
tab character. Version `1` declares that every indel is written reference first;
it is an input-format declaration, independent of a Store's `format_version`.
The next line is the existing column header or the first ALID of a plain list.
Identity table headers retain the resolver's case-insensitive `alid`,
`variant_id` and `id` aliases, splitting generic whitespace, including mixed
spaces/tabs and independent leading/repeated padding in headers and rows.
Unheaded lists retain their first ALID. Routed artifact headers and rows remain
tab-precise TSV so empty routing cells survive.
The declaration applies equally to plain text and gzip inputs,
is allowed only once at the start, and an unsupported version is refused.
SNV-only and equal-length-substitution inputs remain usable without it in a 0.3
build; a 0.4.0 build requires version 2 on every input (§4.0).

Every reader MUST refuse the first indel in an unmarked input, naming its row
and ALID and requiring regeneration with reference-first indels (owner, 16 Nov
2026, issue #381, ADR 0079). Both lexical orders are refused: a sorted legacy
deletion has the same bytes as a valid reference-first insertion, and an
unsorted row elsewhere proves nothing about that row. No reader guesses from
allele order, a filename, a genome match or a content fraction, or swaps alleles.
A detached Store Variant Table follows this rule even beside a manifest: these
readers do not open and verify the release envelope. Regenerate a separate
declared reference rather than prepend a marker to legacy or published bytes.

`variants.reference` owns the declaration and refusal for both its full routing
reader and its streaming ALID iterator. The Dense and Hybrid single-pass
builders, Hybrid's legacy reference-panel reader, the resolver's Variant
Reference loader and BESD's streamed lift check all use it. Streaming consumers
exhaust the input before using their result, even when no positions are wanted;
an unrequested indel cannot bypass the rule. Their retained memory remains
bounded by the ALID set or requested intersection, not by the routing table.

A Variant Reference artifact (`*.variant-ref.tsv.gz`, which
`extract-variant-reference` writes) records such a lift, so that a single-pass
build routed by it stores what the two-pass build stores. Its columns are
`alid`, `chromosome`, `position`, `a1`, `a2`, `rsid`, `routed_source_keys` and
`reoriented_keys`, after the declaration above. Both artifact writers, including
streaming extraction's first gzip member, always emit that declaration. A row's
ALID is formed from the projected alleles;
`routed_source_keys` lists, `;`-separated, the source keys
(`chrom:pos:ref:alt`, as each source spells them) that route to it; and
`reoriented_keys` lists those of them whose lift makes the other allele `A1`,
whose statistics a build routed by the artifact re-orients (§5). A
reverse-strand key whose `A1` does not change, such as a substitution whose
reverse complement keeps its order (`AT`/`CA` reads `AT`/`TG`), is in
`routed_source_keys` alone, under its projected ALID.
An empty cell lists no keys. A list with an empty element or a key named twice
is refused, naming the row, and so is a re-oriented key its row does not route.

Every extraction before issue #354 named the routing column `source_keys` and
recorded no re-orientation. Such an artifact cannot say which keys were
re-oriented, and may name a reverse-strand key's ALID on the source's strand,
so every reader of a Variant Reference MUST refuse one whose header names
`source_keys`, rather than read it as re-orienting nothing or check a lift
against its ALIDs: the single-pass builds, `build-ragged-besd`'s lift check
and `resolve-analyses --variant-reference` all do. It is extracted again. The
column was renamed for the converse: an engine before issue #354 requires
`source_keys`, so it refuses a new artifact rather than route it without its
re-orientation. A plain ALID list and a Store Variant Table name no such column;
they still need the declaration above if they contain indels. The tab-separated
declaration also makes the previous full Variant Reference reader refuse an
unknown header rather than accidentally read a new artifact as a plain list
and discard its routing. Older independent consumers have no such guarantee;
use an upgraded engine for declared references. This changes no Store Release
format, array or existing Store-reading behavior.

The BESD builder (`build-ragged-besd`) checks its lift, and records that it
did. Given `--variant-reference`, a reverse-strand lifted variant whose alleles
the reference spells on the other strand fails the build naming the variant; a
variant the reference names with a *different* allele pair, or does not name at
all, is counted rather than failed — a Variant Reference is a variant list, not
a genome, and cannot say that a variant it omits does not exist. A lift with no
reference warns and is recorded as unchecked rather than passing as verified.
That release's `manifest.json` `provenance.lift` records the source Reference
Assembly, the chain, the reference (or `null` when none was supplied) and the
verified / other-variant / absent counts (issue #284, ADR 0062), `n_lifted`
(the sites the chain mapped), `n_off_primary` (those it placed off the primary
assembly, which §4 leaves out and the Admission record counts as `lift_off_primary`)
and `n_outside_sequence` (those it placed in a GRCh38 gap or past a contig's end,
counted as `in_assembly_gap` or `past_contig_end`, #410): `n_lifted` is the sites it
placed plus those two.

A `.esi` names an effect allele and another, and neither the reference, so its
indels are undeclared and dropped (§4.0). A 0.4.0 build MAY be given a table that
names the reference of some (`--indel-references`, ADR 0129): each is then a
declared indel, checked against GRCh38 and normalised as §4.0's table says, and
an indel the table omits stays dropped as `indel_reference_undeclared`. The
table's `path`, `sha256` and `n_indels`, and the `.esi` rows it declared and left
undeclared (`n_esi_rows_declared`, `n_esi_rows_undeclared`), are recorded in
`manifest.json`'s `provenance.indel_references`. A reader treats the release's
indels as any other's.

A 0.4.0 Ragged release MAY be built from several BESD file sets (`build-ragged-besd
--file-sets`, ADR 0130), each one tissue's, on GRCh38. Each set is admitted by this
section's rules on its own, and the release's axis is the union of the sets'. A cell's
frequency is its own set's, checked once a set (§9.1), and an Analysis id two sets hold
MUST be refused. `provenance.source_besd_file_sets` then replaces `source_besd_prefix`:
one entry a set, in the order given, with its `prefix`, `tissue`, `sha256` (of `esi`,
`epi` and `besd`), `n_variants`, `n_analyses`, `n_associations`, `n_collisions` and
`n_collision_groups`, `indel_references` (as above, or `null`) and, where frequencies are
stored, `eaf_orientation` (`outcome`, `r`, `n_overlap`, `n_sites`).

A lift that lands two ESI entries on one canonical variant is ambiguous, and
MUST be dropped, not resolved: a source of 9,000,000 rows cannot fail the way
one Analysis can, and nothing in the file set says which of the two entries a
probe's association belongs to. Every entry in such a group is dropped, with
its associations — never one of them kept, chosen by position, allele order or
row order — so no Analysis holds one `variant_index` twice (§11). Where the two
entries are two source loci, it is §4's lift collision (#325), found by the one
rule (`drop_lift_collisions`): each probe's rows there are counted as
`lift_collision` and the Admission record's `lift_collisions.tsv` names each
locus. The same refusal applies to a source that lists one variant under two
entries, one locus's two allele orders after a lift or any two entries without
one, because it is the store's invariant that is at stake rather than the
chain's: those rows are counted as `off_axis`. `build-ragged-besd` reports
either drop on stdout and in
`provenance.lift` as `n_collisions` (entries dropped) and `n_collision_groups`
(contested variants), beside `n_lifted`; a same-assembly build has no lift
record to hold them, and carries the same two fields in the provenance's root
(issue #304).

The Dense and Hybrid builders lift through the same projection and re-orient
their statistics from it, but they do not perform this allele check and record
no `provenance.lift`; nothing in this section requires them to until one is
added deliberately.

`build-ragged-ssf` lifts too (issue #386). A Ragged SSF Store is one build,
GRCh38, and every manifest row declares its source's build: a row that declares
none is refused. A source on hg19 (GRCh37) is read oriented in its own build,
lifted by `--chain-file`, which any such row requires and which is refused before
any source is read when it is missing, and re-oriented by the rule above. Its
sites are placed together, through the placement Variant Routing uses
(`place_sites`), once every Analysis's rows have been admitted: the failure rate
`--liftover-failure-threshold` bounds (default 0.01) is the lifted group's, as in
the Dense and Hybrid builds. Three drops are counted in the Admission record, per
Analysis, as `lift_unmapped` (the chain places the site nowhere),
`lift_off_primary` (it places it on an alt, random or unplaced contig) and
`lift_ambiguous` (a Routing Key that a lifted source and a source already on
GRCh38 both declare: two loci that share a string, dropped from the Analyses of
both, as Pass 1's union drops it). Two source sites that lift onto one variant
are not one Analysis's duplicate rows: they are two variants (a lift collision),
and every row of both is dropped and counted as `lift_collision`. A
lifted Store records `provenance.lift` as `build-ragged-besd` does, with
`n_unmapped`, `n_off_primary` (sites lifted onto an alt, random or unplaced
contig, counted as `lift_off_primary` and left out), `n_outside_sequence` (sites
lifted into a GRCh38 gap or past a contig's end, counted as `in_assembly_gap` or
`past_contig_end` and left out) and `n_ambiguous` (Routing Keys) beside `n_lifted`
(the sites the chain mapped: those it placed, the ambiguous and collided ones
among them, plus `n_off_primary` and `n_outside_sequence`; `n_unmapped` is apart),
and `reference: null`: the lift is not checked against a Variant Reference. A Store
whose sources are all on GRCh38 records no `provenance.lift`. A build with any
non-GRCh38 source holds every Analysis's admitted rows in memory until the lift
has placed them; a GRCh38-only build reads one Analysis at a time. A lift that
leaves no variant refuses the build, naming each Analysis's `lift_unmapped`,
`lift_ambiguous`, `lift_off_primary` and `lift_collision` counts, after the Admission record is finished.

Cross-Store identity is:

```text
reference_assembly + ALID
```

(From 0.4.0, `reference_assembly + CPRA`, between releases of one
`cpra_normal_form`, §4.0.)

`rsid` is an alias, not primary identity.

One rsid MAY name several Store-local Variant Indices — a multi-allelic site,
or one position stored under both allele orders — so an rsid is not a key.
Resolution therefore has two contracts (issue #109): an API returning a *set*
of variants MUST return every row the rsid names, and an API whose contract is
a single variant MUST resolve to the lowest Store-local Variant Index among
them. Neither may silently pick an arbitrary one.

Where a build obtains the `rsid` column, and what wins when inputs disagree,
is part of the contract (issue #255). *This is the 0.3 series' rule; 0.4.0 replaces it*
(§4.0, ADR 0110): there a variant's rsid is dbSNP's, joined on its CPRA, and no source's
name is harvested.

- A build that reads its sources (a two-pass build, or a single-pass build
  whose reference names no variants) takes the **first non-empty** rsid a
  source names for a variant, in `(rank, site)` order — Pass 1's manifest-order
  reduction, so the first Analysis listed that names the variant. A later
  source's different name for the same variant does not replace it, and a `.`
  or empty cell names nothing and never clears an earlier name. Several source
  coordinates that canonicalise to one ALID therefore take the answer of the
  one that sorts first, not of the one that appears first in a file. The one
  exception is a routing key that its sources name differently, below.
- A GWAS-SSF source, read directly or through a Column Map, names a variant by
  the first of its `rsid` and `variant_id` cells that names an rs identifier,
  normalised before any name is compared (issue #306): a `;`-separated list
  names its first item that begins `rs`, and an rs identifier ends at its first
  `:`, so the compound `rsN:pos:a:b` names `rsN`. A cell with no such item names
  nothing. Harmonised GWAS Catalog files write one name both ways —
  `rs199633771:13122834:C:T` in one Analysis and `rs199633771` in another for
  the same variant — and the normalisation makes them one name. The GWAS-VCF
  reader's `ID` and the FinnGen reader's first comma-separated `rsids` item are
  read as before.
- A routing key spells a coordinate's alleles upper-cased, as identity does
  (above), so source coordinates spelt in different case are one stored
  variant on every build. Every build that harvests — a two-pass build, or a
  single-pass build, whatever its reference names (#258) — compares the names
  those spellings carry, by one rule, and so does Variant Reference extraction
  (issue #379), and so do `build-ragged-ssf` and `build-dense` over the rows
  they admit: when
  their sources name it with different (normalised) rsids, nothing in the
  sources says which is right, and `build-hybrid --on-rsid-conflict` decides
  (issue #306); `build-dense`, `build-dense-vcf`, `build-ragged-ssf` and
  `extract-variant-reference` have no such option and always refuse. Which
  source is listed first therefore never decides such a name. Under
  `build-hybrid`, `refuse`, the
  default, fails the build and names the routing key and both names. `drop` gives **no
  rsid** to every stored variant such a key routes to, over the build's final
  combined routing — even when a second routing key reaches the same variant
  with a name of its own (the same site reported in the other allele order),
  because the variant's sources still disagree on its name. (A variant whose
  routing keys are each named consistently, but differently from each other, is
  reached by no disputed key and keeps the first name, by the rule above.) The
  variant is
  written with `rsid` `.` and left out of the rsid search index, exactly as a
  variant no source names: a lookup by any of its names finds nothing, and
  lookups by ALID and position find the variant and all of its associations.
  Either way the build's JSON summary carries `rsid_conflicts`: the `policy`;
  `n_keys`, the number of such routing keys among the harvested sites, stored or
  not; `n_variants`, the number of stored variants they reach, which `drop`
  leaves unnamed; and `sample`, the first 20 keys in genomic order, each with
  its distinct names in `(rank, site)` order. A build that compared names and
  found none disputed — even one whose sources name nothing — reports `0` and
  `0`. `n_keys` and `n_variants` are `null`, never `0`, for a build that
  compared no names across sources: a release built before #258 from a reference
  that named its variants, or a resume of a checkpoint that predates the option
  (below). A variant a disputed key reaches that the reference names keeps the
  reference's name under `drop` (below), and is not counted in `n_variants`;
  under `refuse` the dispute still fails the build, since the sources' names are
  compared whichever name is stored. A
  checkpointed build records the policy and the counts, and resuming it under
  the other policy is refused. A resume past the fold does not harvest again, so
  one whose recorded counts are missing is refused too, unless its checkpoint
  predates the option (records no `on_rsid_conflict`); its counts are then
  `null`.
- `build-ragged-ssf` harvests only the rows it admits, in Manifest Row order
  and file order, and gives a variant the first non-empty rsid among them, by
  the rule above (issue #400). A row that names nothing gives way to a later
  row that names the variant, whichever spelling either row uses.
- `build-dense` harvests only the rows Association Admission keeps, in
  manifest row order and file order, and gives a variant the first non-empty
  rsid among them, by the rule above (issue #379). It compares the spellings
  each row's `ReaderBatch` carries, and refuses a disputed name as
  `build-dense-vcf` does.
- A `build-ragged-besd` file set lists a variant once, and two of its rows
  that canonicalise to one variant are both dropped, with their associations,
  so no two names ever meet there.
- A single-pass build given `--variant-reference` MUST NOT write a `rsid`
  column blank simply because the reference it was given is a plain ALID list,
  or names only some of its variants (#258). Whatever the reference names, the
  build runs the same Pass 1
  harvest the two-pass build runs for its candidates and their `(rank, site)`
  order, keys those candidates with **exactly the key normalisation the build's
  own association routing uses** (alleles upper-cased, allele order kept),
  and then rekeys
  them **once** over **one combined site → ALID routing** — the reference's own
  source keys, plus a Hybrid build's fold for off-reference rows — so a name
  always lands on the ALID its association lands on and the global first
  candidate in `(rank, site)` order wins, whichever partition routed it. Where
  Pass 1's own liftover would have chosen a different ALID, the reference wins
  and the disagreement is logged.
- **A reference's own names win, and the harvest fills the rest (#258).** When
  the reference carries rsids (a `*.variant-ref.tsv.gz` artifact or a Store
  Variant Table), a variant it names MUST be written with the reference's
  name, whatever its sources call it; the build counts the variants whose
  sources name them otherwise in a warning, and does not refuse them, since a
  curated reference may rename. Every variant the reference leaves unnamed —
  its own unnamed rows, and a Hybrid build's fold-discovered Overflow rows —
  MUST take the harvest's name by the rule above, exactly as if the reference
  named nothing. The reference's names are applied to the one rekeyed map, so
  the Store Variant Table and the rsid search index carry them. An
  artifact extracted from the same manifest names every variant its sources
  name, by the same first-name rule, so its names are stored unchanged. The
  harvest is Pass 1 in full: every source's variants are read, and an hg19
  source's are lifted with the build's chain under `--liftover-failure-threshold`,
  so a build against a named reference that passed before #258 can now refuse
  on that threshold, and a dispute among its sources refuses under `refuse`
  even at a variant the reference names. It is not cheap: a build that used to
  read no source pays it, measured on OGS-00004 (nine GWAS-SSF Analyses, 20 M
  source variants, serial) at about 13.5 min of a 44 min build, some 30 %, and on
  OGS-00005 at about 7 min of 31. A release built
  before #258 from a reference that named some rsids wrote every variant it
  left unnamed with no rsid, even where a source named it. There is no
  `validate` rule: an empty rsid is what a release holds for any variant no
  source names, and the release keeps no source to say one did, so the
  guarantee is the build's (the harvest's value oracle and the written-table
  read-back).
- Whatever its reference names, the resulting names are identical to the
  two-pass build's **for every variant both axes carry**, save that a variant
  the reference names carries the reference's name.
- **A Hybrid release's Ragged Overflow holds only variants with a stored
  association (#257).** A variant off the Dense Component's axis that no
  Analysis holds an association of — every source row of it unusable (`SE=0`,
  a blank effect or SE), or every row dropped as a conflicting duplicate — is
  on no Hybrid build's shared axis, and its rsid is not stored, because the
  variant is not in the Store (owner's ruling, 27 Nov 2026). The two-pass build
  (`--reference-panel`) finds such a variant in Pass 1's union, which reads
  every source row before Association Admission judges it, and so does a
  single-pass build that routes as the two-pass build does (a reference with no
  source keys and an hg19 source, #260, above); a single-pass build finds one
  only where its fold meets two spellings of a variant that disagree, or where
  a `--reference-panel` narrows its reference. Each drops it once Pass 2 and
  the fold have placed every association, and remaps the Overflow onto the axis
  without it. The two build modes therefore write the same variant table and
  arrays from the same sources and panel. A variant on the Dense Component's
  axis is never dropped: an Analysis that does not observe it holds the
  missing marker there (§15). Each dropped variant's ALID is listed, one a
  line under the header `alid`, in `unassociated_variants.tsv` beside the
  Admission record's `admission.json`, written only when there is one, and the
  build's JSON summary counts them as `n_off_panel_without_association`;
  `validate` warns of a release that holds one (`hybrid.overflow_associated`,
  §20.0). No
  Analysis's counts change: each of the variant's rows was dropped, and
  counted, for its own reason. A single-pass build reports only the variants it
  routed, so the count is not comparable across build modes; the Store is.
  `rsid_conflicts.n_variants` counts only stored variants, so a disputed key
  that reaches only a dropped variant is counted in `n_keys` and not in
  `n_variants`. A release built before #257 by a two-pass build, or by a
  single-pass build whose fold dropped every row of a variant, may hold such a
  variant on its axis, with its rsid and no association.
- A build that harvests (every single-pass build, and a two-pass build) MUST
  fail rather than publish a variant table that disagrees with the rsids the
  sources and its reference named. Two checks run before
  publication: the resolved ALID → rsid map is compared exactly with an
  independently computed expectation — the reference's own names first, ahead
  of every source, then the raw harvest candidates walked
  through the build's own key function over the *same final combined* routing,
  first non-empty per ALID, and under `--on-rsid-conflict drop` with every ALID
  that a routing key it finds named differently reaches expecting no name unless
  the reference names it — so a
  wrong value, a missing entry, a key-normalisation collapse that keeps the wrong
  name, a disputed variant left named, a reference name lost or overridden, or
  an extra entry fails;
  and the written table is read back row for row against that map, so a stale
  map or a table lost in the write fails too. A release whose sources genuinely
  name no variants is valid, and builds normally — neither check can fire for it.

Every Store Release assigns compact Store-local Variant Indices. Variant Indices MUST NOT be assumed stable across releases or stores.

Dense Observed-Only releases use a tabix-backed Store Variant Table:

```text
variants.tsv.gz
variants.tsv.gz.tbi
variant_offsets.npy         (0.2 and 0.1)
variant_alid_utf8.npy       (from 0.3.0)
variant_alid_offsets.npy    (from 0.3.0)
variant_alid_keys.npy       (from 0.3.0)
variant_alid_order.npy      (from 0.3.0)
variant_position.npy                     (from 0.3.0)
variant_position_chromosomes.npy         (from 0.3.0)
variant_position_chromosome_offsets.npy  (from 0.3.0)
variant_source_alid_state.npy            (from 0.3.0)
variant_source_alid_utf8.npy             (from 0.3.0)
variant_source_alid_offsets.npy          (from 0.3.0)
variant_alid_bytes.npy      (0.2 and 0.1)
variant_alid_rows.npy       (0.2 and 0.1)
variant_rsid_bytes.npy
variant_rsid_rows.npy
```

The `variants.tsv.gz` table MUST contain one row per Store-local Variant Index,
sorted by chromosome, position, effect allele, other allele, and variant index.
The v0.1 dense column contract is:

```text
chromosome
position
variant_index
effect_allele
other_allele
alid
rsid
```

`variants.tsv.gz.tbi` MUST index chromosome and position for genomic range and
single-position lookup. In the 0.2 and 0.1 series `variant_offsets.npy` MUST
contain one fixed-width integer offset per variant row so row-index
materialisation does not require a large SQL variant table; a 0.3.0 release MUST
NOT carry it.

**From 0.3.0 the Variant Table is a convenience** (issue #469, ADR 0102, ADR 0105
§7). No query reads `variants.tsv.gz` or its `.tbi`, and none loads pysam: a row's
ALID is the ALID sidecar's, its chromosome, position and alleles are its ALID's,
its rsID is the rsID index's, its `source_alid` the `source_alid` sidecar's (#470),
and the variant count is the ALID sidecar's rows.
`variants_table()` and resolved rows with variant info are answered so, and give
what the 0.2 series gives from the table, column by column: a row the table gives no
rsID (`.`) has none (`None` in `variants_table()`, `.` in a resolved row), and a
cell naming several (`rs1;rs2`) is that cell, as the table spells it, because the
rsID index holds each row's cell whole. To name a row's rsID the reader inverts the
rsID index: it scans the index's rows for up to 32 rows asked, and otherwise inverts
it once, one `int32` per row. Since the reader takes a row's rsID from the index
alone, the index MUST name every row by the rsID the table gives it and no other,
which `variant_table.rsid_rows` (§20.0) holds a release to; a writer refuses an rsID
wider than the index's 24-byte slot (`UnindexableRsidError`) rather than leave it in
the table and out of every answer. A reader refuses a 0.3.0 release without the
rsID index (`MissingRsidIndex`), rather than read every row as naming none.

The table and its `.tbi` still ship, written with htslib, for tabix, bedtools and R.
A lost or stale `.tbi` is rebuilt from the table, with either of:

```text
tabix -s1 -b2 -e2 -c'#' variants.tsv.gz
Rsamtools::indexTabix("variants.tsv.gz", seq = 1, start = 2, end = 2, comment = "#")
```

Both were run on OGS-00007's table (tabix from htslib, Rsamtools 2.28.0). Each index
decompresses to the bytes of the shipped one, and answers all 170,943 positions alike.

**The ALID sidecar** (format 0.3.0, issue #467, ADR 0105). Four plain `.npy`
files, each memory-mappable and read with numpy alone, name every row's ALID and
find every ALID's row:

| file | dtype | length | holds |
|---|---|---|---|
| `variant_alid_utf8.npy` | `uint8` | total ALID bytes | every row's ALID, UTF-8, concatenated in row order |
| `variant_alid_offsets.npy` | `<u8` | rows + 1 | row `i`'s ALID is `utf8[offsets[i]:offsets[i+1]]`; `offsets[0]` is 0, each later one is greater than the one before (no ALID is empty), and the last is the byte array's length |
| `variant_alid_keys.npy` | `\|S24` | rows | each ALID's first 24 bytes (all of it when shorter), in the order of the full ALID bytes |
| `variant_alid_order.npy` | `<i4` | rows | the row each key belongs to: a permutation of `0..rows-1` |

A row's ALID is two reads; nothing inverts an index to name a row. An ALID's row is
a binary search of the keys for its first 24 bytes. An ALID shorter than 24 bytes
is its key, and the one stored ALID with that key is its match; a longer one is
compared on its full bytes with each stored ALID that shares the key, which run in
full-byte order. Every ALID is indexed, however long, and no ALID names two rows.
`variant_table.alid_sidecar` (§20.0) holds a release to this. The 0.2 series'
`variant_alid_bytes.npy`/`variant_alid_rows.npy` (`|S32`, sorted, leaving out every
ALID wider than 32 bytes) are not written from 0.3.0, and a 0.3.0 release that
carries them fails its closed envelope; a 0.2 release keeps them, and a reader
reads them there. A reader opens the index a release's `format_version` carries and no
other, whatever other files lie beside it, and refuses a release missing it (ADR 0105 §5).

**The position sidecar** (format 0.3.0, issue #468, ADR 0105 §6). Three plain
`.npy` files, each memory-mappable and read with numpy alone, give every row's
position and each chromosome's rows:

| file | dtype | length | holds |
|---|---|---|---|
| `variant_position.npy` | `<u4` | rows | every row's position, in row order; each is at least 1 |
| `variant_position_chromosomes.npy` | `\|S<n>` | chromosomes | each chromosome the release holds, once, as the table spells it, in the order its rows come |
| `variant_position_chromosome_offsets.npy` | `<u8` | chromosomes + 1 | chromosome `k`'s rows are `offsets[k]:offsets[k+1]`; `offsets[0]` is 0, each later one is greater than the one before (no chromosome is empty), and the last is the row count |

The rows are the table's, in its order, so the chromosomes run in the canonical
chromosome order (`1`-`22`, `X`, `Y`, `MT`, then any other label by its text) and
within one chromosome the positions never fall. A writer refuses rows that are not
so, and `variant_table.position_sidecar` (§20.0) holds a release to it: the sidecar
places each row at the chromosome and position the table gives it.

**How a range is answered.** A genomic range is a chromosome and an inclusive
`[start, end]`, and its answer is every row on that chromosome at a position in
it, ascending. The chromosome is normalised as an ALID's is (`chr1` is `1`, `23`
is `X`). From 0.3.0 the reader finds the chromosome's slice of the position sidecar
and binary-searches it twice: the first position at or after `start`, and the
first after `end`. The rows between are the answer, read without the Variant Table,
its tabix index or pysam. A chromosome the release lacks, or an `end` before
`start`, answers no rows. A 0.2 or 0.1 release answers the same range by a tabix
fetch of `variants.tsv.gz` (`fetch(chromosome, max(0, start - 1), end)`), and the
two answer every range identically (ADR 0105 §6). A Hybrid answers from its
shared axis and its Dense Component's, each by its own sidecar. A reader opens the
position sidecar when the release's `format_version` carries it, never because the
files are present, and refuses a 0.3.0 release missing it rather than reading
the range through tabix. It also refuses a sidecar whose chromosomes cannot slice
its rows: offsets that do not number the chromosomes plus one, a chromosome named
twice, or a label that is not UTF-8. A sidecar like that would answer one
chromosome's ranges from another's rows, or from none.

**The `source_alid` sidecar** (format 0.3.0, issue #470, ADR 0105 §8). A row's
`source_alid` is the ALID its source spelt it by, on the source's Reference Assembly:
for a lifted row the pre-liftover ALID, for a row its source already placed on the
release's assembly its own ALID. A row two source variants collided onto (§4 above,
#85) has none, and so has a row Reference Completion added from the panel, which no
source observed. **Only a row some source observed has one (#261).** A build MUST NOT
write a `source_alid` for a row no source observed: a single-pass build routed by a
Variant Reference with no source keys (a plain ALID list, a Store Variant Table) holds
every ALID the reference lists, and writes `.` for each that no source supplied, as the
two-pass `--reference-panel` build writes for a panel row no Analysis observed, so the
two write the same table. To know which, it reads its sources (Pass 1) even when the
reference names its rsIDs; an observed row's `source_alid` is the own coordinate of the
source sites that reached it by the routing Pass 2 uses (matched by Routing Key, or
lifted, #260), never the reference's identity. An extraction artifact's source keys
are coordinates its sources supplied, and are its rows' `source_alid` as before.
`build-dense-vcf` and `build-hybrid` refuse a map they are about to write that names a
`source_alid` no source supplied (`require_observed_provenance`). The check is kept apart
from what it checks: it reads the coordinates recorded from the sites read (Pass 1's
union, an artifact's source keys, the Hybrid fold's resolved keys:
`SuppliedCoordinates`), never the routing's record of what was observed, so a fault in
that record is refused too; `build-hybrid` checks the map after the fold merges in the
off-reference origins, the one it writes; and a plain reference whose routing records
no observation is refused outright. There is no `validate` rule: a release cannot tell an unobserved row from an observed one whose every
association Admission dropped, which also holds none. A release built before #261 from
a plain reference (OGS-00005's 8 Oct 2026 rebuild: 600,977 Dense Component rows) names
such rows by their own ALID. Three plain `.npy` files, memory-mappable and read with
numpy alone, hold it:

| file | dtype | length | holds |
|---|---|---|---|
| `variant_source_alid_state.npy` | `\|u1` | rows | each row's state, in row order: 0, it has no `source_alid`; 1, its `source_alid` is its own ALID, which the ALID sidecar holds; 2, it is another ALID, held below |
| `variant_source_alid_utf8.npy` | `uint8` | total bytes | each state-2 row's `source_alid`, UTF-8, concatenated in row order |
| `variant_source_alid_offsets.npy` | `<u8` | state-2 rows + 1 | the `k`-th state-2 row's is `utf8[offsets[k]:offsets[k+1]]`; `offsets[0]` is 0, each later one is greater than the one before (no held value is empty), and the last is the byte array's length |

A row's state is its `source_alid` compared with its ALID, by the writer. A state-2
row's text is found by its rank among the state-2 rows: the reader gathers their row
numbers once from the state and binary-searches them. Text is held for state-2 rows
alone, so a release built on its own assembly, every row of which names its own ALID,
holds one byte a row and does not repeat the ALID sidecar's text (ADR 0105 §8). A
value is stored whole, however long (an indel's runs past 100 bytes). It holds no
tab, newline or NUL and is never `.`, the table's blank: the writer refuses such a
value, which the table would read otherwise than the sidecar. Nothing searches the
text, so it has no sort keys; the source-fidelity join (`validate --source`) finds a
state-1 row through the ALID index and scans the text for the rest; a release whose
every state is 0 holds nothing to join on, and the join says so, as for a table without
the column. On a release whose manifest records no lift, `validate --source` then lifts
the samples itself; on one that records a lift, `variant_table.source_alid` (§20.0)
fails first and the source-fidelity check is not run. Each row's state
and text equal the table's `source_alid` column row for row, a blank (`.`) there
being state 0, which `variant_table.source_alid_sidecar` (§20.0) holds a release
to. `variants_table()` gives it as `source_alid` (`None` where empty), and a resolved
row with variant info as `source_alid` (`.` where empty), on every format: a 0.2
release reads it from its table, and a table written before the column (seven
fields) gives none. A reader refuses a 0.3.0 release missing the sidecar, rather
than read every row as naming none. A Hybrid carries it at its root only: a 0.3.0 Dense
Component's rows give their shared rows' `source_alid` (§16). A reader refuses one
whose offsets do not start at 0 and end at the byte array's length, and, when it first
reads a value, one with a state outside 0-2 or whose offsets do not number the state-2
rows plus one.

Long alleles MAY use deterministic hashed ALIDs as compact identifiers, but the complete normalised alleles MUST be retained once per variant so exact export and validation do not depend on an irreversible hash. A 0.4.0 release stores every CPRA whole and hashes none (§4.0).

Reference-Completed releases MUST expose Reference Panel Membership as variant metadata, distinguishing Reference Variant Set variants from observed off-panel variants.

## 5. Allele orientation and signed statistics

Every association MUST be normalised to the Store's canonical allele orientation.

**From 0.4.0, every statistic is signed for ALT** (*introduced in 0.4.0*; issue #517,
ADR 0108 §1). The effect allele of every stored association is its CPRA's ALT: beta, z
and the direction of effect refer to ALT, and the stored EAF is ALT's frequency (§9).
This is the convention of OpenGWAS GWAS-VCF (`ES` is ALT's effect), gnomAD's `AF`,
plink and Pan-UKB LD.

- **A builder flips a source row whose effect allele is REF**: it negates z (so beta)
  and complements the effect-allele frequency, the same mechanism that flips for allele
  order in the 0.3 series. Whether a site's effect allele is ALT is decided once, when
  its CPRA is formed (`to_cpra`'s `a1_is_alt`, given the source's effect allele as
  `to_cpra`'s `a1`), and carried on its routing entry (§4.0).
- **A lifted row** is oriented by the projected alleles: its effect allele is projected
  with them (complemented on a reverse-strand block), and the row is flipped exactly
  when the projected effect allele is the CPRA's REF. There is no second re-orientation
  step, because REF is the genome's at the projected position, not the source's order.
- **No per-row orientation flag is stored or returned.** A 0.4.0 query result carries
  the CPRA, REF and ALT (§19), and its statistics are for ALT; the release says so once,
  in `cpra_normal_form.signed_for` (§2). A user whose own effect allele is REF flips
  their own beta once, explicitly (#518's `effect_is_alt` describes their data, not the
  Store's).
- **The signed allele moves from the first column to the second.** In the 0.3 series
  the first allele column, `effect_allele` (the ALID's `A1`), was the allele every
  statistic is signed for. In 0.4.0 the first allele column is `ref`, which no statistic
  is signed for, and the signed allele is the second, `alt`. So the rename is a change of
  meaning: code ported by renaming `effect_allele` to `ref` reads the unsigned allele as
  the effect allele, a silent sign error on every row. Port `effect_allele` to `alt`
  (§21.5).

**In the 0.3 series and earlier**, the rules below hold: a statistic is signed for the
ALID's `A1` (§4.1).

If the source effect allele is not canonical `A1`, the builder MUST swap orientation and negate signed statistics. Z is signed and carries effect direction. SE is non-negative.

A source row is oriented in the source's declared assembly. When a lift onto the release's assembly makes the other allele `A1` (a reverse-strand chain block), the row is re-oriented by the same rule: its z is negated again and its effect-allele frequency complemented again. Every layout applies this one model.

Derived beta is:

```text
beta = z * se
```

## 6. Stored statistics

OpenGWASDB stores the canonical statistic pair:

```text
z
se
```

Requirements:

- `z` is signed.
- `se` is non-negative.
- `se` is on the same Stored Effect Scale as beta.
- beta is queryable but derived from `z * se`.
- p-value is queryable but derived from Z. A source's own p-value is never
  stored; where it is not the Wald p of the source's beta/se, a query returns a
  p the source did not publish. The known circumstances, and what the engine
  does about each, are in [statistic-disagreement.md](../statistic-disagreement.md).
- INFO and sample size MUST NOT be required to reconstruct beta, SE, Z, or
  p-value. EAF is not required to reconstruct beta, Z, or p-value, and is
  not required to reconstruct a legacy or floating-point `se`. A
  residual-coded `se` (§6a) **is** unreadable without the EAF its cells were
  coded against — the observed EAF for observed cells, the Reference EAF for
  imputed cells.

Statistic planes are not required to be floating point, and `z` is not. Their
physical encoding is declared per release, in `manifest.json` (§6a), and is
read from that declaration rather than inferred from a dtype.

## 6a. Statistic encodings

Every Store Release MUST declare an `encoding` object in `manifest.json`,
stating `version` 3 and a plan for each of `z`, `se` and `eaf` -- and, for a
Ragged release or a 0.4.0 Hybrid's Ragged Overflow carrying per-association sample
sizes, `n`; for a 0.4.0 Dense component (a Dense release, or a Hybrid's Dense
Component) keeping some Analyses' per-variant sample sizes, `n_grid`:

```json
"encoding": {
  "version": 3,
  "z": {"kind": "int16_fixed", "scale": 1024},
  "se": {"kind": "int8_residual", "residual_range": 1.0},
  "eaf": {"kind": "int8_residual", "residual_range": 0.5}
}
```

- The declaration is authoritative. A reader decodes what the manifest says;
  validation checks that the arrays agree with it (§20).
- A reader meeting a `kind` it does not implement MUST reject the release
  (§21), not guess and not fall back.
- **The block is required, and there is no reading of its absence.** A release
  that declares no `encoding`, or a block that declares no `version` or no
  `eaf` plan, MUST be rejected. Every such absence used to date a release to a
  pre-reset format — "no block" meant `float16` throughout, "no `eaf`" meant
  ADR 0036's optional plane — and those formats are no longer read (ADR 0041),
  so the inference has nothing left to infer and would only let a malformed
  release of *this* format be decoded as something it is not.
- **`version` MUST be 3.** It identifies the shape of the block, not the store
  format, and is not reset alongside `format_version`: blocks stamped 1 and 2
  were real shapes, and reusing one of those numbers for a third shape would
  recreate the collision the format reset exists to avoid (ADR 0041 §3).
- Issue #157's rule that a release may declare only kinds its own
  `format_version` admits is retired with the versions it gated: one readable
  format admits every kind its parser implements.

**`z` — `int16` fixed point plus an exact overflow table** (ADR 0037 §1). The
stored code is `round(z × scale)`, `scale` = 1024 by default, with two
reserved codes:

| code | meaning |
|---|---|
| `-32768` | missing — decodes to NaN, and the paired `se` MUST also be missing (§15) |
| `-32767` | out of range — the exact `float32` is in the plane's overflow table |
| `-32766 … 32767` | `z × scale`, i.e. −31.998046875 … +31.9990234375 |

The representable interval is stated as exact endpoints rather than "±32":
signed fixed point is asymmetric, and reserving codes makes it more so.

A value outside that interval is **not** clipped and does **not** fail the
build — genuine associations reach |z| = 137.5. It is held exactly, in two
parallel arrays beside its plane:

```text
z_overflow_index   int64, sorted, unique — the cell's flat position in its plane
z_overflow_value   float32               — the exact z
```

A cell's flat position is `variant_index × n_analyses + analysis_index` for a
Dense grid, and the association's ordinal in the concatenated CSR arrays for a
Ragged sequence. The arrays are present whenever `z` is `int16_fixed`, even
when empty. Every out-of-range cell MUST have an entry and the table MUST NOT
describe any other cell (§20).

A non-finite `z` that is not a recorded absence (±inf, or a malformed
statistic) is neither a value nor an absence, and no encoding of it is honest.
A build never stores one: Association Admission drops the source row and logs
it (`z_nonfinite`, ADR 0072), and a writer handed one refuses it.

**`se` — `float16` or `int8_residual`.** Residual coding predicts
`log(SE) = intercept + slope × log(2 × EAF × (1 − EAF))` using decoded,
quantised EAF and two `float32` coefficients per Analysis in
`se_coefficients[n_analyses, 2]`. Codes `-128` and `-127` mean missing and
exact exception; `-126…127` carry a residual at `step = residual_range / 127`.
Exact values are stored in sorted parallel `se_exception_index` (`int64`) and
`se_exception_value` (`float32`) arrays, present even when empty. Dense keys
are `row × n_analyses + column`; Ragged keys are CSR ordinals.

Builders try ranges ±0.5, ±1, and ±2 in order, accepting one only when every
finite SE has decodable EAF, exact exceptions are at most 2% **in every
Analysis** — not pooled over the plane — ordinary-cell relative error is at
most 1%, and measured compressed bytes decrease after codes, coefficients, and
side tables are charged. Otherwise the entire plane is `float16`. An `n` plane
(or `n_grid`) does not change this: the SEs are the same values whether or not
their rows' N is kept, and the gates above bound the residual's error whatever
N did to them. A reader reads an `encoding` block that declares `n` beside
`int8_residual`. Until #586 (ADR 0117, lifting ADR 0067 §4) such a block was
refused, because the residual model has one intercept per Analysis and so
assumes one N per Analysis, and with per-pair N spanning 2.5 decades it measured
a 0.79% worst-case SE error on eQTLGen against `float16`'s 0.049%.
`build-ragged-besd --sample-size-table` still keeps `se` in `float16` beside its
plane, by measuring no residual: that is a builder's choice, not the format's. Zero SE,
non-finite predictions, and out-of-range residuals are exact exceptions, never
clips.

Under either plan no SE above 65,504 -- the largest a `float16` plane holds --
is stored (§15, issue #338): from format 0.2.3 such an association is left out
before the plan is measured, so it plays no part in choosing the range or
fitting `se_coefficients`, and an SE encoder handed one refuses it rather than
narrow it to `+inf` or hold it as an exact exception. A residual exception
table therefore holds no value above 65,504. Nor does a code decode above it.
A code is the nearest step, so a kept SE at or near 65,504 could read up to half
a step above itself (65,520 from 65,504 under a 0.5 range); and a reader predicts
from the frequency it decodes, narrowed to `float32`, which under a steep model
moves the prediction by whole units, so an SE far below the bound could read
above it too (10,000 as 11,806,119 under a slope of 1e9). The encoder decodes
every kept cell's code as a reader will and holds any that would read above
65,504 as an exact exception. That is one decision, with the residual-range and
exact-carry rules (`se_residual_codes`): the candidate measurement, the Dense
rewrite's exception count and the encoder all make it, so the 2% cap below and
the side table's size count these exceptions too.

**Residual SE is all-or-nothing per component, and that verdict is reached
before the fit and the measurements.** One Analysis whose cells carry a finite
SE and no frequency, or from which the fit yields no coefficients — fewer than
two usable cells, or a frequency spread with no variation — leaves the whole
plane, every other Analysis included, in `float16`. This is a property of the
format rather than of any release: the plan declares one encoding for the
entire plane and every reader decodes every cell against it. A build therefore
decides it from one bounded streaming pass over both components, before it fits
a coefficient or measures a candidate, so a plane that cannot be coded never
pays for either; that pass reports which trigger fired and how many Analyses
were responsible. Coding the Analyses that can be fitted and falling back only
for those that cannot would need a representation for "this Analysis is coded
differently", which is format surface with its own version story (ADR 0037,
ADR 0041) and is deliberately not built (issue #229).

**Every cell carrying a standard error owes a finite EAF, exact exceptions
included.** A residual plane is defined over a store whose frequencies are
complete where its standard errors are, and encoding refuses a finite `SE`
whose cell has no frequency rather than absorbing it as an exception — a store
only this package could read is worse than one it declines to write. Nothing
upstream produces such a cell: an imputed standard error is derived from the
panel frequency, so a cell without one gets no standard error either.

The 2% budget is **per Analysis and pooled across a Hybrid store's two
components**, not met by each component separately. What it bounds is storage:
an exact exception stores the source value exactly, so a high exception rate
costs side-table bytes and no accuracy. The quantity that bounds those bytes
for an Analysis is its share over all of its cells, wherever they live. Hybrid
components share one decision, and each must save bytes on its own.

A build holds observed cells alone, so its share is of observed cells. An
Analysis that a splice adds is held to the same share: the exact exceptions
among its observed SEs, over its observed SEs. Its imputed cells count in
neither (ADR 0112 §5, ruling 10 as amended). Their exceptions are recorded, not refused, as below.

**Reference Completion keeps its source's SE model** (ADR 0078, issue #301).
A completed release declares its source's `kind` and `residual_range` (ADR
0038 §4), and every cell it holds is coded against the source's
`se_coefficients`, which it carries unchanged. Every layout re-encodes each
observed cell from its decoded source value, and never refits the model: a
model fitted to the completed rows decodes each observed code to a value the
source never held. Each observed cell is held exactly: its code decodes to the
source's value, and one whose code would decode to anything else is an exact
exception. For example, a source exception whose `float32` value rounds back
inside the range stays an exception. So the source's exceptions carry over
with their values. The rule is the same for a residual `eaf` plane (issue #390):
an observed frequency whose code would decode, by the one EAF decoder, to a
`float32` other than the source's is an exact exception in `eaf_exception_*`,
and one already on a code's value keeps the code, so the exceptions a
completion adds are the cells the source's own exceptions put off the grid. A
Hybrid crossover is not like that: it codes the Ragged Overflow's observation
against the Dense Component's baseline and model, not the Ragged source's, so a
crossover that was an ordinary code under the source's is usually off the grid
under the Component's, and most crossover cells become exceptions. The Dense pass's
band write carries them (the same rule, #593), so each reads back as the source did, and so does the rebuilt
Ragged Overflow, which re-codes each observed cell against the shared model. An imputed
cell is coded against the same model, and one
whose residual falls outside the range is an exact exception, like any other. There
is no `validate` rule for an observed cell completion moved (#390): the completed
release holds only the new code, which is a valid code within the plane's step of the
value, and the value it should equal is the source release's, which `validate` does not
read. The guarantee is completion's, and a completion before #390 may hold an observed
EAF (any layout) or SE (Dense, Hybrid) half a step from its source's.

The 2% budget is the criterion a build uses to choose its range, and
completion does not choose again. Imputed cells may take an Analysis past
2%. Completion never brings it back under by refitting or by writing
`float16`: either would change observed values that §12 says completion
preserves. Instead a Ragged, Dense or Hybrid completion (Hybrid in its Dense Component's manifest, counting the release's final cells: the Dense pass's fills less the cells the crossovers overwrote, plus the crossovers' own; issue #390) records each Analysis's share in
`manifest.json`'s `provenance.completion.se_exceptions` and logs a warning
naming every Analysis above the budget. `validate` does not check the budget:
it bounds side-table bytes, not accuracy. The block holds:

- `budget`: 0.02;
- `analyses`: one entry per Analysis, in `analyses.tsv` order, with
  `analysis_id`, `n_se` (its cells carrying an SE), `n_exceptions`,
  `n_imputed_se`, `n_imputed_exceptions` and `exception_rate`
  (`n_exceptions / n_se`, null for an Analysis with no SE);
- `over_budget`: the ids whose rate exceeds the budget.

It is absent when SE is `float16`, which has no exceptions.

**`eaf` — one of three kinds** (ADR 0037 §2). EAF's *semantics* are unchanged by
the encoding: it is still per (variant, Analysis), still oriented to the stored
effect allele (§5, §9.1), still declared per Analysis by `eaf_scope` (§9).

| `kind` | what the plane holds | written by |
|---|---|---|
| `absent` | nothing — the release has no `eaf` array | yes |
| `float32` | ADR 0036's exact plane | yes |
| `int8_residual` | a quantised logit residual against a per-variant baseline | yes |

There is no present-or-absent kind. ADR 0036's `float32_optional` — where the
plane's *presence* rather than the plan said whether a release had frequencies
— named the contract of a format this build no longer reads, and was deleted
with it (ADR 0041). A release with no frequencies declares `absent`.

**The residual coding.** Three arrays beside the plane, all in the same group:

```text
eaf                   int8    — the quantised residual, one per cell
eaf_baseline          float32 — one per variant of *this component's* axis
eaf_exception_index   int64, sorted, unique — flat position in the plane
eaf_exception_value   float32 — the exact frequency
```

Per-variant frequency arrays (`eaf_baseline` and `eaf_reference`) are chunked
along the variant axis, no more coarsely than the component plane they serve
and never above 200,000 variants per chunk. A multi-chunk-sized variant axis
stored as one chunk is invalid: point queries must not decompress the full
per-variant array.

The transform is the **logit**, `logit(f) = log(f / (1 − f))`, and the stored
code is `round((logit(f) − logit(b)) / step)` where `b` is the variant's
`eaf_baseline` and `step = residual_range / 127`. The logit, and not `log(f)`,
because a residual error of `d` moves `f` by a relative `(1 − f)·d` and `1 − f`
by a relative `f·d`: neither the effect allele frequency nor the minor allele
frequency a user filters on can be wrong by more than `d`. `log(f)` is blind to
the minor side, which for a frequency near 1 is the only side anyone reads.
Measured on real data the two transforms leave residuals of the same width
(FinnGen chr1, 8 endpoints: sd 0.0170 against 0.0169), so the choice costs
nothing.

Two of the 256 codes are reserved, leaving **254** levels:

| code | meaning |
|---|---|
| `-128` | this Analysis reports no EAF at this cell — decodes to NaN |
| `-127` | exception — the exact `float32` is in the plane's exception table |
| `-126 … 127` | `round((logit(f) − logit(b)) / step)` |

so the representable residual interval is `[−126·step, +127·step]`, stated as
exact endpoints for the same reason `z`'s is. A cell that is not an exception
round-trips to within **half a step**, which is a function of the declared
range and must be quoted per range:

| `residual_range` | step (logit) | worst-case relative error |
|---|---|---|
| 0.5 | 0.003937 | **0.197%** |
| 1.0 | 0.007874 | 0.394% |
| 2.0 | 0.015748 | 0.787% |

Three kinds of cell are **exceptions**, held exactly rather than approximated:
a residual outside the interval; a frequency of exactly 0 or 1, which has no
logit; and a cell at a variant with no usable baseline. The exception table has
the same shape and the same rules as `z`'s overflow table: present whenever
`eaf` is `int8_residual`, even when empty; every exception cell MUST have an
entry and the table MUST NOT describe any other cell (§20).

`eaf_baseline[v]` is the median, taken in logit space, of the frequencies the
release's Analyses report at variant `v` that lie strictly inside `(0, 1)`. The
median of an even count is the mean of the two central logits. A variant at
which no Analysis reports such a frequency has a NaN baseline, and every
EAF-bearing cell at it is an exception — there is no honest baseline to code
against, and a substituted one (0.5, say, or a store-wide mean) is exactly the
plausible-looking default this format refuses.

A build MUST fail on a value outside `[0, 1]`: it is not a frequency.

**Which kind a build writes is measured, not inferred from the layout.** The
builder measures the residual spread over its own data and picks the smallest
`residual_range` whose exception fraction is within budget, then compares the
resulting byte total against the `float32` plane and writes `float32` when the
residual coding would not be smaller. A store with roughly one EAF-bearing cell
per variant pays more for the per-variant baseline than the `int8` cell saves,
and nothing stops a Dense manifest spanning several cohorts — a store that
assumed otherwise would clip silently against a range chosen for data it does
not hold.

**Every component writes its own baseline and its own exception table**, against
its own variant axis. A Hybrid release has two: its Dense Component's is
panel-sized, its Ragged Overflow's covers the shared union table. Both
components share one `kind` and one `residual_range`, because they partition one
Analysis's associations and a result assembled from both must be coherent.

**`eaf_reference` — the panel frequency for imputed cells** (ADR 0037 §4). An
imputed cell's EAF *is* the LD Reference Panel's, and it is identical for every
Analysis imputed at that variant, so it is a per-variant constant rather than
per-cell data:

```text
eaf_reference   float32 — one per variant of this component's axis
```

declared by `"reference": true` in the `eaf` block. Which cells it describes is
already recorded, by Association Status (§9, §15): a reader substitutes it on
imputed cells and on no others. It is per **component**, not per release — a
Hybrid release's Dense Component has imputed cells where its Ragged Overflow
does not, and each declares its own plan in its own manifest. A component
declaring it MUST carry the array and an imputed mask; a component carrying the
array MUST declare it.

**An observed cell whose source reported no EAF stays NaN.** It does not fall
back to the panel. FinnGen's frequencies differ from the EUR panel by up to
3000× (max log-residual 8.07, the Finnish founder effect), so substituting a
panel frequency for a missing cohort one would hand a user a plausible number
that is wrong by three orders of magnitude, precisely for the rare variants
they filter on.

`eaf_reference` is declared independently of the plane, `absent` included. A
source whose Analyses reported no frequency at all still gains imputed cells
when it is completed, and those cells have the panel's frequency: such a release
carries `eaf_reference`, no `eaf` array, and reads NaN on every observed cell.
Its Analyses that gained imputed cells declare `eaf_scope=association`, which is
a statement about the arrays and not a contradiction of them — a release holding
only the panel's frequencies still holds frequencies.

The panel may itself declare none. An LD Reference Panel is supplied for
imputation and its frequencies are optional; a completion against one that has
none carries no `eaf_reference` and leaves imputed cells NaN, rather than
failing. In this pipeline that case is vacuous, and deliberately so: an imputed
`se` is scaled by the panel's heterozygosity, so a panel with no frequencies
imputes nothing at all rather than deriving an `se` from a substituted one.
What such a completion protects is the release's *own* frequencies — the run
succeeds and the observed plane survives it. A reader must still handle NaN
here, because the rule is about the panel and not about how any one pipeline
derives `se`.

Constraint: **one LD Reference Panel per completed release**. True of the
completion pipeline today, but load-bearing here, so it is recorded in
`manifest.json` rather than left implicit: `provenance.completion` names the
`ld_panel_id` and `ancestry` the release was completed against. A Hybrid
release records it at the top level as well as inside its Dense Component —
the component is where the imputation happened, but the release is what a
reader opens.

**`n` — the optional per-association sample size** (ADR 0067). A Ragged
release MAY carry a fifth CSR plane, `data.zarr/ragged/n`, and declares it as
`"n": {"kind": "uint32"}`. A release without the plane declares **no** `n` key
at all: unlike `eaf`, there is no `absent` kind, and a block without the key
is every release written before the plane existed and every release since
that was given no sample-size input. A reader meeting an `n` kind it does not
implement MUST reject the release (§21).

| code | meaning |
|---|---|
| `4294967295` (`2³² − 1`) | missing — the build was given no N for this pair; decodes to NaN |
| `1 … 4294967294` | that many participants |
| `0` | invalid — never written; a release holding one fails validation |

`n` has no side table: its codes are its values. It is written only by
Ragged builds and a 0.4.0 Hybrid's Ragged Overflow (below), never by a Dense build or
a Hybrid's Dense Component (whose N is `n_grid`'s, below), and is decoded to
`float64` (exact for every code) with NaN for missing. A 0.4.0 Ragged Reference
Completion carries it (ADR 0116): each observed row keeps its source code exactly,
and each row completion adds, imputed or missing, holds the missing code (§15.1). A
0.3-series source with an `n` plane is refused, as its completion's writers are unchanged.

**`n_grid` — a Dense component's per-variant sample sizes** (*introduced in 0.4.0*,
ADR 0117, #585). A 0.4.0 Dense component MAY carry `data.zarr/n`, a `uint32` grid of
shape `[n_variants × k]` holding the N of the `k` Analyses whose `sample_size_scope` is
`variant_level` (§8), and declares it with the column each holds:

```json
"n_grid": {"kind": "uint32", "analysis_index": [3, 17, 18]}
```

Column `j` of the grid is the Analysis whose `analysis_index` is `analysis_index[j]`;
the list is strictly ascending, names at least one Analysis, and names exactly the
component's `variant_level` Analyses. Its codes are the Ragged `n` plane's table above
(missing `2³² − 1`, `0` invalid), with no side table, and its missing code is also the
array's fill value, so a cell never written reads as missing. A cell whose Analysis
holds no association at that variant holds the missing code. A component without the
grid declares **no** `n_grid` key, which is every Dense component whose Analyses all
have one N, and every one written before the grid existed; a reader meeting an
`n_grid` kind it does not implement MUST reject the release (§21). Only a Dense
component declares `n_grid`: a Ragged release, or a Hybrid's Ragged Overflow, that
declares it is refused, as its N is its `n` plane's. `n_grid` decides nothing else
in the plan.

**A Hybrid's N, one half per component** (*0.4.0*, ADR 0117, #586). A 0.4.0 Hybrid
keeps an Analysis's N in both components: its Dense Component's `n` grid holds the N of
its panel rows, and the root's Ragged Overflow `n` plane those of its Overflow rows.
Each component declares its own half of the plan: the Dense Component `encoding.n_grid`
and no `n`, the root `encoding.n` and no `n_grid`, both or neither. Everything else in
the two plans is equal (§10a). A flagged Analysis (§8) has a column of the grid, which
holds only missing codes where all its N are in the Overflow, and its Overflow cells in
the plane; every other Analysis's Overflow cells hold the missing code. The Overflow's
plane may hold no N at all, where every flagged Analysis's rows are on the panel.
`provenance.sample_size` (§8) is the root's, and covers both components.

Derived artifacts that hold their own copies of `z` — top-hit indexes (§18)
and the Rho Matrix — remain decoded `float32` and are explicitly rebuildable
from the encoded planes. A top-hit index's `z` MUST equal what a query reads
back from the plane, so candidate selection is done on the **stored** value.

## 7. Effect scale

Each Analysis MUST declare Stored Effect Scale from the controlled vocabulary:

```text
sd
log_or
log_hazard
source_units
```

There is no `other` or `unknown` Stored Effect Scale. Unsupported stored scales MUST fail ingestion until the vocabulary is deliberately extended.

`source_units` (ADR 0128) is the source's own unit, for a trait whose SD is not known, so that its effects could not be stored in SD Units. It is the last resort. Such an Analysis MUST name its unit in `effect_unit` (§7b), MUST have `original_sd_method=unavailable`, and has no `original_sd`: a builder divides its standard errors by nothing. `unavailable` beside any other scale is still refused. An engine older than the value refuses a Store that holds it.

An Analysis whose Stored Effect Scale is `sd` MUST have an `original_sd_method` that is a rescaling method (below) or `declared_standardised`: SD Units are claimed only for statistics that were divided by a phenotype SD or arrived already standardised. A builder refuses a manifest row that says otherwise, naming the Analysis, and `validate` fails a Store that holds one (`analyses.sd_scale_standardised`, §20.0), at every `format_version`. A blank `original_sd_method` beside a blank Stored Effect Scale is not a scale and not the vocabulary's missing value: it is an absent declaration, "not standardised, scale unknown" (ADR 0084), and no reader may treat it as SD Units. OGS-00001 and OGS-00002 hold it. A builder does not write it from a manifest that names a scale; `build-ragged-besd` reads a blank cell as absent and builds it, and `build-ragged-ssf` refuses a row with no scale.

`build-ragged-ssf` records `provenance.stored_effect_scale` in `manifest.json` as the scale its rows declare: the one value when they agree, else the distinct values sorted and comma-joined (`log_or,sd`). The per-Analysis scale is `analyses.tsv`'s.

Original Effect Scale MAY be recorded as free-text provenance. For continuous traits, builders SHOULD store effects in SD Units when phenotype standard deviation is available or can be derived with acceptable provenance, by rescaling the source statistics with a per-study phenotype SD rather than reconstructing them from Z, N, and allele frequency (ADR 0029). The method used to obtain that SD (`original_sd_method`) and a dispersion diagnostic over its supporting evidence MUST be recorded as Analytical Metadata (§7a).

Every builder that reads a build manifest applies that rescaling, and applies it
identically: an `original_sd_method` in a tier that carries an SD magnitude
(`source_provided`, `estimated_from_source_maf`,
`estimated_from_reference_maf`, `estimated_from_beta_distribution`) divides each
of that Analysis's standard errors by `original_sd` before the association is
encoded, in `build-dense`, `build-dense-vcf`, `build-hybrid` (its Dense
Component, its Overflow and its off-reference associations),
`build-ragged-besd` and `build-ragged-ssf` alike, and records that
`original_sd` in `analyses.tsv` (§7a). The divide is one module's, applied where
a writer judges what a Store holds (`storable`, ADR 0084): a builder hands each
Analysis's SD with its source's SEs, and a writer handing SEs a Store already
holds — a Reference Completion, an encode — hands none: an SE MUST be divided
exactly once. A builder judges `original_sd_method` as the manifest spells it,
and refuses a spelling outside the vocabulary — a padded `' source_provided '`
included — in every builder alike, rather than build a Release that records it
and then fails validation. `z` is scale-free and MUST be stored as the source gave it, so
dividing the SE never moves it. In every one of them a magnitude that is
missing, non-finite or not positive refuses the build, naming the Analysis: an
`inf` SD would store every SE as `0`, and `0` or a negative SD is no divisor. A
tier that carries no magnitude (`declared_standardised`, `binary_trait`)
divides by nothing and is refused if a magnitude is supplied beside it, and
`unavailable` is refused, for any scale but `source_units`, because nothing may be
standardised without an SD that was established (issue #18, #366).

A `log_or` or `log_hazard` Analysis has `n_cases` and `n_controls`, or says they are not
known (ADR 0128): both blank, with a `sample_size_kind` that is stated and is not
`case_control`. One count without the other, or a blank kind beside blank counts, is a
manifest fault: it cannot be told from a count somebody forgot.

## 7b. Effect labels

Beta's unit is not all a reader needs. Five optional per-Analysis columns, in the build
manifest and `analyses.tsv` alike, say the rest (ADR 0128, opengwasdb-stores ADR 0047):

| Column | Question | Values |
|---|---|---|
| `effect_unit` | which source unit? | free text, such as `mmHg`; given exactly where the scale is `source_units` |
| `effect_type` | what does beta describe? | `additive`, `interaction`, `main_effect_in_interaction_model` |
| `effect_exposure` | the exposure in the model | free text, such as `sex`; required for an `interaction`, allowed for a `main_effect_in_interaction_model`, refused otherwise |
| `effect_exposure_unit` | the exposure's unit | free text; only beside `effect_exposure` |
| `effect_derivation` | how was it produced? | `direct`, `mtag`, `genomic_sem` |

A blank cell, and an absent column, mean **not known**. A reader MUST NOT read either as
`additive` or `direct`, and a builder MUST NOT infer one: it copies what the manifest says,
and refuses a value outside the vocabulary or a contradiction, naming the Analysis.
`validate` reports the same (`analyses.vocabularies`, `analyses.effect_labels`, §20.0).

The columns are additive, so `format_version` does not move. All five are present where the
manifest carried any, and none where it carried none, which builds the Store it built
before. A splice keeps them from whichever side records them, the other side's rows blank.

No label removes an Analysis from any answer. P and Z compare across scales and types. Beta
compares only between Analyses of one scale and one type.

## 7a. Analytical Metadata, Attribution Metadata, and `analyses.tsv`

A Store Release MUST carry its own Analytical Metadata — metadata affecting the
interpretation of association statistics — and its own Attribution Metadata —
metadata establishing how an Analysis may be cited, licensed, and attributed —
so a downloaded or mirrored copy remains usable and interpretable without a
catalogue service (ADR 0030, ADR 0034). Both live entirely in `analyses.tsv`,
one row per Analysis, keyed by `analysis_index`, **identically across every
Primary Storage Layout** (ADR 0034) — Ragged is not exempt, and `index.sqlite`
MUST NOT hold a second, layout-specific per-Analysis metadata table. This
column list is a **breaking revision** of the one ADR 0030 originally
specified (ADR 0034, further narrowed by ADR 0035's retirement of `gene_id`/
`gene_name`): a Store Release built against a prior column list is not a
valid Store Release against this one, and no reader is required to accept
both.

```text
analysis_index
analysis_id
analysis_label
trait_ontology_id            (CURIE, e.g. EFO:0001073; blank when unmapped)
trait_ontology_label
tissue
context
trait_chr                    (blank for Analyses with no single genomic position)
trait_bp
stored_effect_scale
effect_unit                  (this and the next four: see §7b; blank means not known; present exactly when the build manifest carried any of the five, or a splice kept them, ADR 0128)
effect_type
effect_exposure
effect_exposure_unit
effect_derivation
assigned_ancestry
ancestry_assignment_method
ancestry_prop_<population>   (repeated, one column per reference population)
sample_size_kind
sample_size_scope
sample_size
n_cases
n_controls
eaf_scope                    (see §9; blank or `absent` when the build stored no EAF)
eaf_source                   (see §9.1; `study` or `reference_panel`: whose frequencies the `eaf` cells are; blank means `study`; present exactly when the build manifest carried the column, or a splice kept it, ADR 0123)
original_effect_scale
original_sd
original_sd_method
original_sd_dispersion
license
publication_doi
publication_pmid
consortium
first_author
completed_against   (Reference-Completed releases only; null when unimputed)
completion_median_pearson_r   (Reference-Completed releases only)
completion_n_imputed_total
completion_n_missing_total
completion_observed_maf_floor    (0.4.0 Reference-Completed releases only, §12.2: the Analysis's observed MAF floor; blank where it has none or was not completed)
completion_n_below_floor_total   (0.4.0 Reference-Completed releases only, §12.2: targets its LD blocks skipped below that floor)
completion_reference_n   (0.4.0 Reference-Completed releases since #587 only, §12.2: the reference N the Analysis's fills were scaled to, a positive number, from which a reader states an imputed row's `effective_n`; blank where it was not completed; on every row or none. A splice adding an Increment that records it to a 0.4.0 SOURCE that does not, completed before #587's ruling, writes it for every row: each kept completed row's `sample_size`, the reference N under the rule before that ruling, recorded as a fill and not as evidence that the completion applied that rule (below), and blank for a kept row not completed or with no positive `sample_size`; the lineage entry records it (§2b, #579). An Increment that does not record it is refused by a SOURCE that does. Spelt as `spell_reference_n` spells it (§12.2): a whole count without a decimal point, as the largest stored N of an Analysis that keeps per-variant N always is, or the shortest round-tripping decimal of a fractional `analysis_level` `sample_size` as Python's `repr` writes it (`10000.5`; `1e-05` below 0.0001). The column's absence alone does not show that a SOURCE was completed before #587's ruling (#579): for a kept `analysis_level` Analysis the splice's fill is the reference N under either rule, but for a kept Analysis that keeps per-variant N it rests on that absence alone and is not evidence of the rule its completion applied: it is a recorded fill pending evidence of that rule validated independently (#596), which opengwasdb does not do yet. A reader refuses, naming the Analysis, an imputed row whose value is blank, cut short or otherwise spelt, and never states its `effective_n` from `sample_size` instead (§8, §19; #597))
n_missing_se_out_of_range   (associations not stored for an SE above 65,504; required from format 0.2.3)
eaf_orientation      (see §9.1; `passed`, `failed` or `unverified`; blank only on a store built before the check existed)
eaf_orientation_r    (the observed correlation; blank when none was computed)
eaf_orientation_n    (variants the correlation was computed over)
observed_maf_floor   (0.4.0 Observed-Only releases built since #568, §12.2: the Analysis's Observed MAF Floor, the smallest MAF of its stored observed frequencies; blank where it stores no usable frequency; on every row or none; a completed release drops it)
effect_consistency   (see §9.2; `passed` or `skipped` on every row; all five columns are present on a release built since #510, none on one built before)
effect_consistency_reason             (when skipped, one of `no_source_p_value`, `all_se_from_p_value`, `too_few_rows`, `joint_test_p_value`; blank on a pass)
effect_consistency_median_abs_delta   (finite float: median |log10 p implied − log10 p reported|; blank when skipped)
effect_consistency_median_delta       (finite float: the median signed difference; blank when skipped)
effect_consistency_n                  (positive integer: source rows the medians were taken over; blank when skipped)
effect_consistency_n_hits_z           (non-negative integer: scanned rows past 5e-8 by beta/SE)
effect_consistency_n_hits_p           (non-negative integer: scanned rows past 5e-8 by source P)
effect_consistency_n_z_only_far       (non-negative integer: past 5e-8 by beta/SE but failing 5e-7 by P)
effect_consistency_n_p_only_far       (non-negative integer: past 5e-8 by P but failing 5e-7 by beta/SE)
effect_consistency_n_rows_scanned     (non-negative integer: scanned usable rows, SEs derived from P included)
effect_consistency_hits_disagree      (`true` when either side meets §9.2's disagreement rule, else `false`)
se_from_p_value                       (fraction of scanned usable rows whose SE was derived from P; blank when not measured, never 0 for unmeasured)
n_hits_5e8   (count of associations at p <= 5e-8, genome-wide significant)
n_hits_5e6   (count of associations at p <= 5e-6, suggestive)
n_hits_5e4   (count of associations at p <= 5e-4, nominal)
n_loci_5e8        (Clump Leads of the 5e-8 tier; present exactly when the release declares `clumps`, §18.1)
n_unclumped_5e8   (observed 5e-8 rows its LD Store could not clump; present exactly when `n_loci_5e8` is)
```

`trait_chr`/`trait_bp` are in the Store's `reference_assembly`, as every
variant coordinate is. A builder that lifts a source's variants lifts these
with them, through the same build and chain (issue #433), for `build-ragged-besd` and `build-ragged-ssf`. A position the
chain places nowhere, or on a different chromosome, is not kept in the source's
assembly: the Analysis's `trait_chr`/`trait_bp` are left blank, and the build
records the loss outside the Store, as ADR 0072 keeps a Store's bytes
independent of its record: the printed build summary counts the Analyses and
names them, and `trait_positions_unlifted.tsv` beside the Admission record's
`admission.json` names every one (the record's reset removes it, so it always
describes the build that wrote the record). Nothing is added to the manifest. A
build whose unlifted share exceeds the variant lift's failure threshold is
refused. `build-dense-vcf` and `build-hybrid` carry no Trait position.

Every column beyond `analysis_index`/`analysis_id` MAY be blank for an
individual row when genuinely unknown or not applicable — a phenotype-level
Analysis leaves `trait_chr`/`trait_bp` blank; a Trait with no clean ontology
mapping yet leaves `trait_ontology_id`/`trait_ontology_label` blank rather
than fabricating one. `trait_ontology_id` is not required to be unique — one
Trait MAY have several Analyses (differing by cohort, ancestry, model, sample
subset, or meta-analysis) that share it, and it MAY be blank on some or all of
them. There is deliberately no other Trait-identifying column: a raw,
source-native trait identifier alongside `trait_ontology_id` was considered
and rejected (ADR 0034) as recreating the same "which column is authoritative"
ambiguity `phenotype_id` had. This extends to gene identity for gene-centric
(pQTL) Analyses: `trait_ontology_id`'s CURIE contract is polymorphic by Trait
kind, so an Ensembl gene ID (e.g. `ENSEMBL:ENSG00000152256`) belongs there and
in `trait_ontology_label` (`"Ensembl"`) rather than in dedicated `gene_id`/
`gene_name` columns, with the gene symbol carried as free text in
`analysis_label` (ADR 0035). `trait_ontology_label`'s meaning is therefore
polymorphic along with `trait_ontology_id`'s: for an EFO/MONDO CURIE it MUST
be that specific term's human-readable name; for a gene-centric CURIE, whose
human-readable name is already `analysis_label`, it instead names the
identifying vocabulary (`"Ensembl"`) rather than repeating the gene name.
`analysis_id` MUST be unique within a Store Release.

An Analysis whose `original_sd_method` carries an SD magnitude (§7) MUST record
that magnitude in `original_sd`, finite and positive: it is the SD its standard
errors were divided by, and the one value that reads them back in the source's
units. `validate` fails a row that gives such a method with an `original_sd`
that is blank, non-finite or not positive (`analyses.original_sd_recorded`,
§20.0), at every `format_version`. `build-ragged-ssf` before issue #366 wrote
exactly that row, while storing its source's standard errors undivided; OGS-00006,
OGS-00024, OGS-00025 and OGS-00026 (4,443 Analyses) are such Releases, and
`validate` fails them until they are rebuilt or repaired.

For CORE build-input manifests (stores #175), optional `info_score_threshold`,
`imputation_score_column`, `imputation_score_kind`, and
`imputation_score_provenance` are per-Analysis shared-core policy inputs. They
are not inferred from source headers. A manifest omitting all four has no INFO
filter; a literal `NaN` threshold without a mapping explicitly means unavailable
and also has no filter. A numeric threshold, including zero, MUST be finite in
`[0, 1]` and MUST accompany an exact source column name, a kind of
`imputation_info` or `imputation_r2`, independent provider evidence in
`imputation_score_provenance`, and an INFO-capable Source Reader (currently
`opengwasdb.gwas-ssf`). Partial declarations, a mapping without a numeric
threshold, malformed thresholds, and a declaration alongside `NaN` are invalid.
The declared source column must occur exactly once with the declared spelling;
the GWAS-SSF reader rejects absent, padded, or ambiguous source header columns
when it opens the file. These inputs define an ingestion policy, and a CORE
build applies it: every builder (issue #175; since #357 not the Hybrid alone,
ADR 0072) passes the declaration to the Source Reader and drops every
association the policy excludes — a usable score
strictly below a positive threshold, or a score that is missing, malformed,
non-finite or out of `[0, 1]` — before Dense/Overflow routing, before the EAF
orientation check and before the Top-Hit Counts, so nothing a declared
threshold rejected can be stored, counted or oriented. A score exactly equal to
the threshold is kept. A literal `NaN` threshold and an explicit zero drop
nothing while remaining distinct recorded states. An Analysis that declares a
score and has no usable value anywhere in its source fails the build, naming
that Analysis.

What a Hybrid build filtered and how much it dropped is recorded per Analysis
in `manifest.json`'s `provenance.info_score.analyses` (stores #175): one entry
per Analysis of the build-input manifest, in `analyses.tsv` order, each carrying
`analysis_id`, `info_score_state` (`legacy_absent`/`unavailable`/`disabled`/
`filtered`), `info_score_threshold` (null when none was declared or the score is
unavailable), `associations_observed`, `associations_retained`,
`associations_below_threshold`, `associations_missing`, `associations_malformed`,
`associations_nonfinite`, `associations_out_of_range` and
`associations_usable`. The denominator is the associations the Analysis's Source
Reader yielded after its own effect/SE admission, **not** raw source lines and
not the whole-file canonical-row counts `resolve-analyses` reports separately:
`associations_observed` = `associations_retained` +
`associations_below_threshold` + the four unusable dispositions, and
`associations_usable` = `associations_retained` + `associations_below_threshold`
under a positive threshold. After a splice adds an Analysis whose build declared a policy
into a release whose build declared none, each kept Analysis's entry is reconstructed
from what the absent block meant (`legacy_absent`, no threshold) with every count
**null, unknown** (ADR 0112 §4, #522), and the same holds the other way round for the
added Analyses: the arithmetic above holds only among known counts, and an aggregate
over any unknown count is unknown, never the known counts summed. The whole block MUST be absent when no
build-input row declared a policy — an absent block means the manifest declared
none, never "nothing was dropped" — so a legacy manifest's release records
exactly what it did before this filter existed. A splice's block is the policies
that survive it (#597): it is written where an entry it keeps or adds declares one
(any state but `legacy_absent`), and omitted otherwise, so dropping or replacing every
Analysis that declared one leaves no block, never one of reconstructed entries with
nothing declared. Each entry it keeps or adds must be the whole entry a build writes:
exactly the fields above, a state its threshold allows (none: `legacy_absent` or
`unavailable`; zero: `disabled`; positive: `filtered`; any declared threshold:
`no_usable_scores`), each count a non-negative integer or null; `--plan` refuses any
other, naming the input, before anything is staged. `provenance.maf.analyses`
(stores #176; `maf_state`, `maf_threshold`, `associations_below_threshold`,
`associations_missing`, its undeclared state `unavailable`) follows the same rules. A policy may be `unavailable` or
`disabled` for some Analyses of a table and `filtered` for others; every entry
appears whenever the threshold column is present at all.

A build-input manifest MAY carry `p_value_test`, per Analysis, declaring which
test its source's p-value comes from (ADR 0085): `wald_1df`, `joint_2df` or
`mr_mega`. Every builder that checks effect consistency (§9.2) reads it: a
`joint_2df` Analysis is recorded `skipped: joint_test_p_value`, since a joint
2-df p cannot witness the stored coefficient; an `mr_mega` Analysis is refused
unread, since MR-MEGA's `beta/se` is a t-statistic, not a z; a `wald_1df`
Analysis is checked. The column is optional in a build-input manifest, unlike the
resolver's, where every row declares one: an Analysis with no column or a blank
cell is checked as `wald_1df`, and if its p is a joint test after all the build
is refused naming the declaration that would skip it. Any other value refuses the
build, naming its Analysis.

A build-input manifest MAY carry `eaf_source`, per Analysis (ADR 0123): `study`, the
Analysis's own frequencies, or `reference_panel`, the LD panel's, which the registry gives
a study that reported none (opengwas/opengwasdb-stores#640). An absent column or a blank
cell is `study`; any other value refuses the build, naming its Analysis. Every builder
copies it into `analyses.tsv`, a blank cell as `study`, and keeps a `reference_panel`
Analysis out of the EAF orientation check (§9.1). A manifest without the column builds a
Store without it, so a Store built before the column existed, or without it, is unchanged.
A row that pairs `reference_panel` with `ancestry_assignment_method=af_assigned` or
`original_sd_method=estimated_from_source_maf` is refused before any source is read, as
`analyses.eaf_source` (§20.0) would refuse the Store; `build-ragged-besd` refuses
`reference_panel` outright, since a BESD file's frequencies are its `.esi`'s, shared by
every probe. `resolve-analyses` reads the column too: a `reference_panel` Analysis gets no
ancestry fit, since one would return the panel's ancestry whatever the study's; the
manifest's `assigned_ancestry`, the publication's super-population, stands unfitted
(`gate_reason=panel_frequencies`, `source_trusted_no_af`), or it is Unassigned; and its
phenotype SD, which it must declare `estimated_from_reference_maf`, is estimated from the
frequencies its file holds (opengwasdb-stores ADR 0046 §8); the beta-distribution tier
reads no frequency and is unchanged. `assign-ancestry` reads the same two columns from a
source manifest: it reads no `reference_panel` source, records the same unfitted
assignment, and writes `eaf_source` into the Catalogue when the manifest had it, so a
build from the Catalogue carries it; `calibrate-ancestry` keeps such a row as it is.
`estimate-phenotype-sd` estimates a `reference_panel` row's reference tier from the
frequencies its file holds, whatever `--af-source` says, and refuses its source-MAF tier.

What a manifest generator writes for an Analysis whose frequencies are the LD panel's
(ADR 0123):

- `eaf_source=reference_panel` in the build manifest and in the resolve manifest;
- `assigned_ancestry`, the publication's super-population, in the resolve manifest, and
  blank where the publication gives none;
- `original_sd_method=estimated_from_reference_maf` for a quantitative Analysis whose SD is
  estimated from frequencies; never `estimated_from_source_maf`, which a blank method also
  means for a quantitative one, and which is refused;
- `ancestry_assignment_method=source_trusted_no_af` where `assigned_ancestry` is given, and
  `unassigned` where it is not; never `af_assigned`, which is refused.

A build-input manifest MAY carry `sample_size_column_exclusion_reason`, per Analysis
(#585): non-blank, it says the source's sample-size column (GWAS-SSF's `n`/`N`, a
Column Map's, an association TSV's `n`/`sample_size`, a GWAS-VCF's FORMAT `SS`) is not a
sample size, and why.
Every builder then reads no row N for that Analysis -- it neither resolves the column
nor parses nor stores what it holds, so neither a header naming it twice nor a cell that
is no number stops the build -- except that htslib still parses every value of a
GWAS-VCF's declared FORMAT tags, so a Float `SS` holding text fails the read, loudly; and a Dense build records the reason in
`provenance.sample_size.excluded` (§8). A z-score source derives each row's SE from that
column (§6), so a z-score source with the field is refused. Blank or absent, the column
is read as a sample size, and a header naming it twice (`n` beside `N`, `sample_size` or
a padded `n `) refuses the build, naming this field.

`analyses.tsv` MUST be sufficient on its own to interpret every Analysis's stored
effect scale, sample-size semantics, ancestry, and licensing/citation terms —
this supersedes the general requirement in §3 that "Analysis metadata MUST be
sufficient to interpret stored effect scales, sample-size semantics, and source
provenance," which this section makes concrete. `index.sqlite` MUST NOT
duplicate any column of `analyses.tsv`; large, fine-grained, tooling-only
evidence (such as Reference Completion Quality at LD-block-by-Analysis
granularity, §12) stays SQLite-only, with only its per-Analysis rollup
appearing in `analyses.tsv`.

`n_hits_5e8`/`n_hits_5e6`/`n_hits_5e4` are Analytical Metadata too (ADR 0032): a
signal of study power and test-statistic-inflation risk, derived at build time
from the store's own top-hit index (§18) and never recomputed at query or render
time. A store whose associations are split across more than one on-disk top-hit
index for the same Analysis (a Hybrid store's Dense Component and Ragged
Overflow Component) records the sum, since the two partition an Analysis's
associations disjointly. Each count is exactly the rows its tier holds for the
Analysis -- a Hybrid root's both components' tiers, a Dense Component that carries
its own table (before 0.3.0) its own -- and `analyses.top_hit_counts` (§20.0) holds
it to that. A completion that rewrites a tier recounts from the tier it wrote
(#509). A release whose counts disagree with its tiers is repaired in place by
`opengwasdb recount-top-hits` (§21.4, ADR 0107).

`n_loci_5e8` and `n_unclumped_5e8` are Analytical Metadata beside the Top-Hit
Counts, from the release's stored Clumps (§18.1, ADR 0106, amending ADR 0032).
`n_hits_5e8` stays the raw count. `n_loci_5e8` is the number of the Analysis's
Clump Leads: rows of its clump slice whose `lead` is their own offset.
`n_unclumped_5e8` is the number of its rows marked absent (−1) or ambiguous (−3):
observed associations its LD Store could not clump. Imputed rows (−2) are in
neither, because they are not clumped by design. For an Analysis that was clumped
both are non-negative integers, 0 included, and `n_loci_5e8 + n_unclumped_5e8 ≤
n_hits_5e8`. For an Analysis that was not clumped (−4: a blank `assigned_ancestry`,
or one with no LD Store in the group's `ld_stores`) both are **blank, never 0**: a
0 would claim the Analysis has no locus. The two columns are present exactly when
the release declares `clumps` (§2): a release that does not is not clumped, and a
reader does not read its absent columns as blank. A Hybrid has one
`analyses.tsv`, at its root (§16, #472), and its two columns count both
components' rows, as `n_hits_*` does; each component's own row counts are in its
group's `clumps` attribute (§18.1). Like
`n_hits_*`, both are computed when the component is written and never at render
time.

`n_missing_se_out_of_range` counts the Analysis's associations the Store does
not hold because their SE is above 65,504, the largest a `float16` plane holds
(§15, issue #338, ADR 0068). It is a non-negative integer. A release at format
0.2.3 or later MUST record it on every row, 0 included; in a release before
0.2.3 the column MAY be absent or blank, which means **unknown, never 0**. Each
writer counts what it leaves out; a Hybrid store's root counts both components
and its Dense Component counts its own cells, as the Top-Hit Counts do. A
Reference Completion records the source cells it does not carry and the fills
it leaves missing, the two parts per Analysis in
`provenance.completion.se_out_of_range` (`observed` and `imputed`, each a list
in `analysis_index` order), and its count is their sum plus its source's count
where that is known. A source at 0.2.3 or later records one, which is carried
forward. A source before 0.2.3 records none: its count is unknown, and is never
read as 0. Its completion counts instead each source association above 65,504
as it meets it -- exactly, because a completion reads every observed cell of
its source -- so the completed count is the two parts alone. A completion that
could not count a source's cells exactly would record the count as unknown
(blank), never as 0; none does. **A counted cell may hold an imputed value after
completion:** the count says how many of the Analysis's source associations the
Store could not hold, and a completion may impute a cell its source's build left
out, as it imputes any missing cell. The count is store-only: a build manifest
never carries it.

`observed_maf_floor` (#568, owner ruling of 8 December 2026) is Analytical Metadata a 0.4.0
build derives from what it stored, as it derives `n_hits_*`: each Analysis's Observed MAF
Floor (§12.2), the smallest `min(f, 1 − f)` over its stored observed associations with a
usable frequency, a Hybrid's over both its components, written as the shortest decimal text
that reads back as the same 64-bit float. Every 0.4.0 builder (`build-dense`,
`build-dense-vcf`, `build-ragged-ssf`, `build-ragged-besd`, `build-hybrid`) derives it once
its arrays are written, from their decoded frequencies, by the one owner
(`opengwasdb/store/observed_maf_floor.py`), so it is after admission and after the encoding
plan, and is to the bit the floor a completion of the release would derive. An Analysis with
no usable frequency records it blank, never a default; every row records it or none does. A
Reference Completion reads it rather than passing over every frequency first (§12.2). A
0.4.0 release built before #568 has no column, and its completion derives the floors as
before; a 0.3.x build writes none, so its `analyses.tsv` is unchanged. **A completed release
drops the column.** Its `completion_observed_maf_floor` is the floor the completion read (or
derived), where it completed the Analysis, and is blank where it did not. A completed
release is no completion's source, and a splice codes an added Analysis's frequencies
again, under SOURCE's plan (measured on the splice fixture: 0.1 stored as 0.100122 under
`int8_residual`), so the column would no longer be what it stores. A completion itself,
its Hybrid crossover included, carries every observation code for code (`carried`, #390). `validate` holds a recorded floor to the stored frequencies, exactly, and fails a
completed release that carries the column (`analyses.observed_maf_floor`, §20.0). The column
is derived and rebuildable, and moves no `format_version` (§21.1).

## 8. Sample size metadata

Sample size semantics are represented by kind and scope.

Sample Size Kind:

```text
total
case_control
effective
variant_level
```

Sample Size Scope:

```text
analysis_level
variant_level
```

OpenGWASDB MUST NOT present sample size inferred from effect statistics as an observed participant count.
A 0.4.0 Reference-Completed release's `effective_n` (§12.2, §19) is the Analysis's
reference N scaled by an imputed cell's score. The reference N is its `completion_reference_n`
where the release records that column (#587). In a release that records none -- completed
before that ruling, or stripped of the column, which its absence alone does not tell apart
(#579) -- an Analysis's `sample_size` is the reference N only where both rules give it:
where the release keeps no per-variant N at all, or where the Analysis is
`analysis_level`, which stores none. So a reader refuses, naming the Analysis, an imputed
row (#597):

- whose `completion_reference_n` is blank, cut short, or not spelt as §12.2 spells it (a
  fractional value for an Analysis that keeps per-variant N included), or whose
  `effective_n` would overflow a `float64`;
- of an Analysis that keeps per-variant N in a release without the column. Reusing a
  reference N for one needs positive evidence of the rule its completion applied,
  validated independently of the column's absence (#596). A splice's fill from
  `sample_size` (§7a) is not that evidence, and opengwasdb does not check it yet.

`effective_n` is returned under its own name, on imputed rows only, and never as `n`. A
row's observed `n` that falls back to the Analysis's figure (a `variant_level` row with no
stored N, an imputed row included) is its `sample_size`, never its `completion_reference_n`
(§19).

A Ragged release MAY store a sample size **per association**, in the `n` plane
(§6a, §11, ADR 0067). It is a build input -- for a BESD build, a per-pair table
keyed by `.epi` probe ID and `.esi` SNP ID, such as eQTLGen's published
`NrSamples` -- and never a value recovered from `z`, `se` and EAF: a pair the
input does not name is stored as missing, not estimated. The input's path,
sha256 and match counts are recorded in `manifest.json`'s
`provenance.sample_size_table` (`n_rows`, `n_rows_matched`,
`n_rows_unmatched`, `n_associations`, `n_associations_missing`). An Analysis
holding at least one per-association N declares
`sample_size_scope=variant_level`; its `sample_size` column keeps whatever
per-Analysis figure its manifest supplied.

A 0.4.0 **Dense** release keeps each source's own row N where it varies (ADR 0117,
#585), and so do a 0.4.0 **Hybrid**, in both its components, and a 0.4.0 **Ragged**
release `build-ragged-ssf` writes, in its `n` plane (#586, §6a). A row's N is the one its source reports: a GWAS-SSF's, Column Map's or
association TSV's N column, or a GWAS-VCF's FORMAT `SS` where its header declares the
tag, read as the file spells it rather than as a 32-bit float (`.` missing; any other
cell that is not a finite number refuses the build, naming the record). It is never derived from anything else, so a source with neither
reports none. The rules, applied by every Dense build (`build-dense`, `build-dense-vcf`)
`build-hybrid` and `build-ragged-ssf` to the cells it stores (after normalisation, Association Admission
and duplicate resolution, so a dropped row's N goes with it, a collapsed site keeps its
first row's, and a lift's allele swap leaves it as it is; in a Hybrid, the off-reference
fold too, which keeps each row's own N and a collapsed key's first row's). A Hybrid's
Analysis is judged once, over every row it stores in either component: one whose Dense N
is one figure and whose Overflow N is another varies.

- An Analysis whose stored N vary **at all** is `sample_size_scope=variant_level`,
  and its N are stored (§6a): a Dense release's in a column of the `n` grid, a Ragged
  release's in its cells of the `n` plane, and a Hybrid's in both, its panel rows' in its
  Dense Component's grid and its Overflow rows' in the root's plane. Variation is
  judged on the source's N, before rounding: `1000.1` and `1000.4` vary, and store
  `1000` twice. A missing N among present ones is a variation. Every other Analysis is `analysis_level` and
  stores no N; its `sample_size` says all there is. The rows decide: a manifest's
  `analysis_level` gives way to them, and the Analysis's provenance entry records it as
  `declared_sample_size_scope` (null where the manifest declares none); a manifest's
  `variant_level` for an Analysis whose stored N do not vary refuses the build.
- A non-whole N (an effective N such as `63549.7`) is **rounded to the nearest whole
  count, half to even** (`numpy.rint`), once, before encoding. **A stored N therefore
  differs from its source's by at most 0.5.** `provenance.sample_size.analyses` records,
  per flagged Analysis, its `source_file`, the `column` read, `n_rows` and `n_missing`,
  and `n_rounded` and `max_rounding` (the rows rounded and the largest distance one
  moved).
- An N below 1 is no sample size: the build stops, naming the Analysis and the row.
  Nor is a column whose largest N, over every component, is under 1% of the Analysis's
  positive `sample_size` (a count of studies, #587): the build stops, naming the
  Analysis, its largest N and its `sample_size`.
  A build-input manifest whose source has an `n` column that is not a sample size says
  so in `sample_size_column_exclusion_reason` (§7a); that Analysis then stores no N, and
  `provenance.sample_size.excluded` records its id and the reason.
- Only a 0.4.0 release holds the grid or, from `build-ragged-ssf`, the plane: a
  0.3-series Dense, Hybrid or GWAS-SSF Ragged build that would write one is refused
  rather than dropping the N. `complete-dense` and `complete-hybrid` carry the N they are
  given into the completed release (§12.2, #587). Otherwise a 0.3-series build writes its
  Analyses' `sample_size_scope` as its manifest gave it, and none of these rules apply.

`sample_size` keeps the manifest's per-Analysis figure whatever the scope.

A 0.4.0 Dense release built before these rules is given its N, as the builder would have
given it, by `opengwasdb repair-sample-sizes` (§21.4, ADR 0118).

Physical sample-size encoding is an implementation detail. Builders SHOULD choose the smallest lossless representation compatible with source data, including scalar counts, total N plus constant case fraction, sparse residuals, or full per-variant counts. For the Dense grid, ADR 0117 records the measurement: plain `uint32` codes under the release's Zstandard and bitshuffle, chosen over a delta filter, a per-Analysis dictionary and `float32`.

## 9. EAF and INFO metadata

EAF Scope and INFO Scope use the same values:

```text
absent
variant
association
```

EAF and INFO are optional metadata, and neither is needed to reconstruct beta,
Z, or p-value, nor a legacy or floating-point `se` (§6). The exception is a
residual-coded `se` (§6a), which decodes against the EAF planes its cells were
coded against — the observed EAF for observed cells, the Reference EAF for
imputed cells — so a release carrying one is not reconstruction-independent of
EAF, and validation requires a complete `eaf` plane beside it (§20).

Variant-scoped EAF or INFO is valid only when the builder can establish that one value is genuinely shared. Builders MUST NOT average differing association values into variant-scoped values.

**From 0.4.0 the stored EAF is ALT's frequency** (*introduced in 0.4.0*; §5, ADR 0108
§1): an observed cell's is the source's effect-allele frequency, complemented where the
source's effect allele is REF; an imputed cell's Reference EAF (`eaf_reference`) is the
panel's frequency of the CPRA's ALT. In the 0.3 series and earlier it is A1's (§4.1).
Nothing else in the EAF planes changes: their encodings (§6a), scopes and the
residual-coded `se`'s dependence on them are the same, and a release's EAF still
describes the allele its statistics are signed for.

For imputed associations, EAF comes from the LD Reference Panel when stored. EAF provenance is inferred from Association Status:

- observed association: source EAF, or NaN where the source reported none;
- imputed association: reference-panel EAF, held once per variant in
  `eaf_reference` (§6a).

An observed cell never takes the panel's frequency: the two are not
interchangeable, and the difference between them can be three orders of
magnitude (§6a, ADR 0037 §4).

Each Analysis declares its EAF Scope in `analyses.tsv`'s `eaf_scope` column
(ADR 0036), derived by the builder from what it actually stored rather than
copied from a build manifest. Builders emit `absent` or `association`;
`variant` remains specified but unimplemented, since no ingestion path can
establish that one value is genuinely shared. Reference Completion carries
observed EAF across unchanged, and stamps `association` on an Analysis that
gained imputed cells in a release carrying `eaf_reference` — that Analysis now
stores a frequency for those cells, and the declaration follows what the
release holds rather than what its source reported.

`eaf_scope` is per Analysis and the `encoding` block (§6a) is per release: two
granularities of the same fact, which validation cross-checks (§20). A release
declaring no `eaf` plane while an Analysis declares `eaf_scope=association` is
invalid, and so is the reverse — unless the release declares `eaf_reference`,
in which case it does hold frequencies for its imputed cells and the Analyses
that gained them say so. On a Hybrid release the question is asked of **every**
component: `analyses.tsv` describes the Analyses of both, and `eaf_reference`
is per component, so a release whose frequencies are all in its Dense Component
is not a contradiction of its top-level plan.

### 9.1 EAF orientation is verified, and the verification is recorded

Stored EAF MUST describe the *stored* effect allele (§5). A source that
reports `effect_allele_frequency` against the other allele produces a store
whose every frequency is wrong by `1 - f`, with nothing in the row to show it:
`0.42` where the truth is `0.58` is a perfectly plausible frequency. This is
not hypothetical — `GCST003566` in the `gwas-catalog-eur-hybrid` pilot does
exactly this (ADR 0037 §6, issue #115).

An Analysis added to a Hybrid is checked against SOURCE's EAF Baselines, which can include
panel frequencies. That is sound: the added study's own frequencies are compared with a
reference, as a reference-panel check does. A panel Analysis (`eaf_source =
reference_panel`) is never checked, so the circular case, a panel Analysis against a panel,
does not arise (ADR 0123 decision 9).

Builders MUST therefore correlate each Analysis's A1-oriented EAF (from 0.4.0,
ALT-oriented, §5) against a reference, oriented to the same allele, over a deterministic sample of the overlapping variants, and MUST
fail the build when the correlation is negative. The reference is an external
panel where one is supplied; otherwise, for a build of three or more Analyses,
it is the consensus of the other Analyses — which can establish that Analyses
disagree but not which is right, so an inconsistent build fails rather than
dropping a study.

A BESD file set is the one source whose Analyses share their frequencies: the
`.esi` reports one per variant, and a build asked to store it
(`--store-esi-eaf`, opt-in) stores that one value at that variant for every
probe (`1 − f` where the canonical orientation flipped the allele). Its check
is therefore run **once, over the `.esi`**, against the supplied reference, and
the one outcome is recorded against every probe that stores a frequency, under
`provenance.eaf_orientation.scope = "source_file"` (ADR 0067). It MUST NOT fall
back to a consensus of probes: they agree by construction, so a consensus would
certify the `.esi` against itself. With no reference, every such probe records
`unverified`.

The check MUST NOT be interpreted where it cannot be. Below a minimum overlap,
or below a minimum frequency variance on either side, the Analysis records
`unverified` — never `passed`. An Analysis that stores no EAF likewise records
`unverified`: there is no wrong column, but neither is there a checked one, and
the two must not read alike.

The evidence is about a **stored, source-derived** frequency column, and only
about that. A Reference-Completed release whose components declare no `eaf`
plane at all carries the panel's `eaf_reference` and nothing else (§6a): its
Analyses declare `eaf_scope=association` because the release holds frequencies
for their imputed cells, but no cohort reported those frequencies and none can
be reported against the wrong allele — `panel_a1_eaf` orients the panel by
construction, through the same reader this check uses. Such an Analysis
therefore requires no orientation evidence, and a blank `eaf_orientation` on it
is correct rather than missing. Requiring evidence there asks for a check on a
column that does not exist, which no build can supply: it rejected every
Reference-Completed release built from a source with no frequencies of its own,
which is the release §6a exists for.

The reference itself is checked before it is trusted: one whose frequencies
exceed 0.5 for only a negligible fraction of its variants is minor allele
frequency, which is symmetric about 0.5 and would correlate a flipped source at
r ≈ +1. Such a reference is **refused outright** — the build fails on the
reference, not on the Analyses, because nothing correlated against it would mean
anything.

The threshold is on the *sign* of `r`, not its strength. A genuine study can
correlate weakly with a reference panel — `GCST007320` in the
`gwas-catalog-eur-hybrid` pilot reads +0.878 against the UKB EUR panel where the
other nine read above +0.99 — so a floor on `|r|` would reject real data while
adding nothing: the defect this catches sits at −0.999.

An Analysis whose frequencies are the LD panel's (`eaf_source=reference_panel`,
§7a, ADR 0123) is not checked at all, under any baseline, a supplied reference
included: the panel's frequencies agree with any panel of that ancestry, and with
one another, by construction, so a check of them would read `passed` whatever the
study's effect direction. It records `unverified`, with no `r` and an `n` of 0, and
its provenance record carries `eaf_source: "reference_panel"` and a note that says
why. It joins no consensus and does not count towards the three a consensus needs,
nor does a variant only it holds take a place in the sample another Analysis is
checked over. A Ragged build draws that sample from the variants the other Analyses'
admitted rows reach, before a conflicting duplicate pair drops a variant from an
Analysis's records, as it does when no panel Analysis is present, so an Analysis is
checked over the same variants with or without one. Since nobody failed to verify it, it does not make a build with a reference
need `allow_unverified`. Validation reports it apart from an Analysis whose own
frequencies could not be verified (`eaf_orientation.panel_frequencies`, §20.0), and
refuses a `passed` beside it (`analyses.eaf_source`). An Increment's check against
its release's EAF Baselines leaves it out the same way.

The outcome is Analytical Metadata: `eaf_orientation` (`passed`/`failed`/
`unverified`), `eaf_orientation_r` and `eaf_orientation_n` in `analyses.tsv`,
with the reference's identity and checksum, the sample size, and each
Analysis's evidence in `manifest.json`'s `provenance.eaf_orientation`.
Validation checks the recorded evidence rather than the panel, since a Store
Release must stay interpretable after the panel it was built against has moved;
re-deriving the answer from the store's arrays is a separate audit that takes a
panel as input. That audit (`audit-eaf-orientation`) does not read an Analysis whose
`eaf_source` is `reference_panel`: it reports it `unverified`, marked as the panel's,
and lists it under `panel_frequencies`.

A correlation is deliberately used in preference to any threshold on the *size*
of the difference: a bottlenecked cohort's frequencies legitimately differ from
a reference panel's by three orders of magnitude (FinnGen, max log-residual
8.07) while still correlating at r = +0.995, because a bottleneck changes
magnitudes, not direction.

### 9.2 Each stored z is checked against its source's p-value, and the check is recorded

Nothing in a row can tell an odds ratio from a log-odds ratio: both are finite
numbers, and a `beta` column holding odds ratios beside a log-scale standard error
gives a z that is wrong by a scale on every row and plausible on none looked at
alone. The source's own p-value is the witness (ADR 0069). Every build compares
`z = beta / se` with it on each Analysis's source as its first read of the sources,
before it lifts, routes or writes anything, and refuses the build naming every
Analysis whose effect contradicts it: the median of
`Δ = log10 p_implied − log10 p_reported` over a bounded sample of the source's
first 1,000,000 rows (after Association Admission) has `|Δ|` above 1.0, or a
signed median above 0.1. OGS-00032 and OGS-00033 were published with eleven such
Analyses (median `|Δ|` 24.5 to 1.2 × 10¹²) because the check ran only in the
resolver, and their Resolution Records predated it (#510). A GWAS-SSF source's
p-value is its `p_value` column; a GWAS-VCF's is `FORMAT/LP`, `p = 10^-LP`; a
Column Map's is the column it maps to `p_value`. A source whose format cannot
carry one (BESD, an association TSV, a GWAS-VCF whose header declares no `LP`, a
Column Map that maps no `p_value`) is recorded without a record being read.

The outcome is Analytical Metadata, one row per Analysis (§7a):
`effect_consistency` is `passed`, with both medians and the rows compared, or
`skipped`, with the reason the check could not be made — `no_source_p_value`
(the source carries no p-value: see above), `all_se_from_p_value`,
`too_few_rows` (fewer than 50 compared) or `joint_test_p_value` (the build
manifest declares `p_value_test=joint_2df`, §7a, ADR 0085). The scan also counts significant-variant disagreement exactly, over every usable row it
reads rather than the hash sample. A row whose SE was derived from P is left out of these
counts, and a declared `joint_2df` Analysis has none. `n_hits_z` and `n_hits_p` count rows
at P ≤ 5e-8 by beta/SE and by the source's P respectively. `n_z_only_far` counts rows past
5e-8 by beta/SE whose source P is above 5e-7; `n_p_only_far` is the reverse. A side
disagrees when at least 5 such rows are more than 5% of that side's hits. Either side sets
`effect_consistency_hits_disagree=true`. This is a warning, never a refusal, and does not
change `effect_consistency`: Firth and saddlepoint P-values, genomic control on P and
BOLT-LMM's non-infinitesimal P can disagree beside valid effects and SEs, so a person must
read the paper (ADR 0124). `effect_consistency.hits_disagreement` reports the warning.

`effect_consistency_n_rows_scanned` is the number of usable rows on which the counts and
`se_from_p_value` are based. A build reads at most the first 1,000,000 source rows and the
resolver may stop early, so zero disagreement on that scan is not a whole-file finding. Nor
does an unflagged whole-file scan certify an Analysis: 12 of the 19 known-faulty sources
measured for ADR 0124 were unflagged, including GCST90295950 with 589 far disagreements
among 24,185 beta/SE hits. The flag selects cases for review; it does not prove the others
right.
A Hybrid resumed from a checkpoint written before these columns existed keeps that
checkpoint's recorded verdict and leaves all seven blank (not measured, not a pass); the study
files are not scanned again.
`se_from_p_value` is the fraction of those rows whose SE was derived from P. Blank means
not measured. Z and P remain the source's own on those rows, but their null-variant SEs are
noisy (about 10% median error), which matters when the Analysis is a Mendelian
randomisation outcome.

No build writes
`refused`; validation fails a release that records it. Every build since #510
writes all five columns on every row, so the columns' presence says a release was
built after the check: a release with none of them was built before #510 and is
reported as unchecked, not as passed; a release with some of them, or a blank
outcome under them, fails (`effect_consistency.evidence`, §20.0). A rewrite of a
release built before #510 (a completion, `ogdb rewrite-release --convert-legacy`)
keeps the columns absent.

A published Store keeps no source p-value, so the check cannot be repeated on it.
`associations.z_plausible` (§20.0) audits what a genome-wide Store holds instead:
an Analysis with more than 30% of its observed associations at 5e-8 is not a
genome-wide scan on the scale it claims. A release is genome-wide when its manifest
declares `association_coverage` `gwas`; a cis, cis-and-signals or signals-only
release is not judged, since a strong eGene's window, or a source's chosen signals,
is legitimately mostly at 5e-8. A share above `|z|` 3 is not judged either: a sound
genome-wide source published only below a p threshold has every `|z|` above 3.

## 10. Dense Observed-Only layout

Dense Observed-Only is the first implementation target.

Dense layout stores arrays with shape:

```text
n_variants x n_analyses
```

Required statistic arrays:

```text
data.zarr/z
data.zarr/se
```

`z` is encoded as §6a declares, and carries `data.zarr/z_overflow_index` and
`data.zarr/z_overflow_value` beside it when that encoding is `int16_fixed`.

Optional (ADR 0036), same shape and chunking as the required arrays:

```text
data.zarr/eaf
```

`eaf` is `float32` where `se` is `float16`: the canonical A1 is the
lexicographically smaller allele rather than the minor one, so EAF near 1 is
ordinary, and `float16` spacing near 1.0 (0.00049) would round a MAF of 1e-4
to zero. The array is absent entirely when no Analysis in the release carries
a frequency; per-cell NaN carries per-Analysis and per-cell absence alike.

Optional from 0.4.0, declared by `encoding.n_grid` (§6a, §8):

```text
data.zarr/n        uint32, n_variants x k, the per-variant N of the k variant_level Analyses
```

In Observed-Only Dense stores:

- every present cell represents an observed association;
- unavailable associations are represented by each plane's missing marker
  (§6a, §15) in both `z` and `se`;
- no imputed mask is required;
- the dense variant axis is source-faithful and does not require an LD Reference Panel.

Recommended compression for initial implementation is Zarr with Zstandard and bitshuffle, using benchmarked chunking appropriate for mixed range, variant, PheWAS, and full-analysis extraction workloads.

## 10a. `data.zarr` physical layout in the 0.2 series

The 0.2 series (`0.2.0`, `0.2.1` and `0.2.2`) stores every array as **Zarr v3 with the sharding codec**. The
arrays, dtypes, fill values and encodings are exactly those of 0.1.0 (§10); only
the physical layout changes. A 0.2 release exists because the unit a query
reads — the **inner chunk** — is decoupled from the unit stored as a file — the
**shard** — so the Dense Analysis-axis inner chunk can narrow without
multiplying the file count (ADR 0057, ADR 0021).

```text
format_version 0.1.0   Zarr v2   .zarray / .zgroup, one file per chunk
format_version 0.2.0   Zarr v3   zarr.json, one file per shard
format_version 0.2.1   Zarr v3   the same; a Ragged release's optional regions.tsv (§1)
format_version 0.2.2   Zarr v3   the same; an indel's ALID spelt reference first (§4)
```

**Shards are bounded on both axes.** The Dense VCF builder writes `[all variants
× band]` column bands, so a shard spanning every Analysis is never written whole
(ADR 0057). A Dense shard is `[V_s × A_s]`, with `A_s` a whole multiple of the
Analysis-axis inner chunk. The decided shapes (#246, ADR 0058), which a
conversion takes as parameters, are:

| array role | inner chunk | shard |
|---|---|---|
| Dense statistic planes (`z`, `se`, `eaf`) and the imputed mask (`r2_pred` from 0.4.0) | `[1000, A_c]`, `A_c` the analysis-axis chunk (**decided 64**), clipped to the array | `[100_000, 1024]` (rows × Analyses); the inner chunk MUST tile this shard (**`100000 % V_c == 0` and `1024 % A_c == 0`**), and the shard is clipped only when the array itself is shorter than it |
| Dense per-variant sample-size grid (`n`, from 0.4.0) | `[1000, 64]`, clipped to the array | `[100_000, 1024]`, clipped to the array; its width is the number of `variant_level` Analyses, so it writes no empty chunk |
| Dense per-variant side arrays (`eaf_baseline`, `eaf_reference`) | per §6: the serving plane's variant-axis chunk, capped at 200,000, clipped to the array | about 1,000,000 elements |
| Ragged association sequences (`ragged/z`, `se`, `variant_index`, `eaf`, `imputed` or, from 0.4.0, `r2_pred`) | 200,000, or an explicit `chunks=(...)` | 50,000,000 elements, clipped to a whole number of inner chunks |
| Ragged per-variant side arrays (`ragged/eaf_baseline`, `ragged/eaf_reference`) | per §6 | 10,000,000 elements |
| Ragged exception / overflow tables (`ragged/z_overflow_*`, `ragged/eaf_exception_*`, `ragged/se_exception_*`) | the role policy's 200,000, clipped to the array length | 10,000,000 elements |
| flat Rho arrays | 1,000,000, clipped to the array | about 1,000,000 elements |
| top-hit index columns | 16,384 (as 0.1.0), clipped to the array | `--top-hit-shard-chunks` inner chunks (**decided 64**), clipped to cover the array. The converter may set it to 1, one inner chunk per shard, the "effectively unsharded" variant #246 measured the top-hit query against; the array is a sharded v3 array either way. A builder always takes the decided 64 |
| top-hit per-Analysis offsets | whole array | one shard holding the array |
| Dense exception / overflow tables (Z, EAF and SE) | the role policy's 200,000, clipped to the array length (a shorter table is one inner chunk) | one shard holding the array |
| SE coefficients | `(min(n_analyses, 1024), 2)` | one shard holding the array |
| CSR per-Analysis offsets | 10,000 | one shard holding the array |

The Ragged shards are fixed, not conversion parameters: they are chosen so
OGS-00011's overflow sequences (3,085,080,783 entries) become 62 files of
tens to low hundreds of MB per array rather than one multi-GB file, and its
Ragged `eaf_exception_index` (180,396,687 entries) becomes 19 files rather than
one 1.4 GB file.  The sequence shard is bounded by cells, not by one Analysis's
run, so a future variant-side index can be added beside the Analysis-sorted
arrays without re-sharding them.  A builder writes a Ragged sequence plane one
**whole shard** at a time: a write covering part of a shard is a read-modify-write
of the whole thing, so at a 50,000,000-element shard the flush region follows the
shard rather than the other way around (#249).

`clipped to cover the array` means the smallest whole number of inner chunks
that spans the dimension, so an array shorter than the decided shard gets one
shard of its own extent.  The inner
chunk is `chunk_layout(role, shape, …)`; the shard is `shard_layout(role, shape,
inner_chunk=…)` — one role → layout table in `opengwasdb.store.arrays`, so the
converter and the builders cannot disagree. The top-hit shard width is the
one override a caller passes to `shard_layout` (`top_hit_shard_chunks`); it
applies to `TOP_HIT_INDEX` alone and defaults to the policy's 64.

**A Dense inner chunk MUST tile the decided shard.**  The Dense shard is
`[100_000, 1024]`; a builder that supplied an inner chunk not dividing an axis
of it (`1024 % A_c != 0`, say) is refused, naming the values that do, rather
than silently writing a different shard such as `[100000, 1000]`.  That is the
one way a build could otherwise choose its shard, and a shard the converter does
not reproduce is a layout divergence a reader cannot see.  The one exception is
an array **shorter** than the shard on an axis: its shard is the array's own
extent, so divisibility is moot and it clips.  The default `[1000, 64]` tiles
both axes.

**The builders do not expose the shard shape.** `opengwasdb build-dense-vcf`,
`build-hybrid` and `build-hybrid-from-catalogue` take `--chunk-variants` and
`--chunk-analyses`, and both name the **inner chunk** (the unit a query reads);
the shard is the decided shape above and cannot be overridden on a build. That
is deliberate: the shard is part of the format's contract, a release whose
shard the converter cannot reproduce would break the identity #249 checks, and
a build-time shard knob is a way to write a release whose layout nothing else
in the release records. The converter keeps its `--dense-shard` and
`--dense-analysis-chunk` because it reproduces a chosen layout and records it
in `provenance.zarr_v3_conversion`; a builder chooses the format's layout and
records it in the same three places as any Dense release.

The inner chunk is the role policy of `opengwasdb.store.arrays` (`chunk_layout`)
and the shard its companion `shard_layout`; a shard MUST be a whole multiple of
the inner chunk on every axis, and a layout that is not is invalid rather than
clipped.  For a Dense plane the reverse also holds: the inner chunk MUST tile
the decided shard, or `shard_layout` refuses it (§10a).

The codec chain is Blosc Zstandard / clevel 3 / bitshuffle inside the
`sharding_indexed` codec — the v3 spelling of the 0.1.0 compressor. An array
written uncompressed in 0.1.0 (the `z`/`eaf` exception and overflow tables)
stays uncompressed inside its shard. Every shard carries the codec's own
`crc32c` index codec.

**Where the layout is recorded.** A 0.2 release records the Dense planes'
inner chunk and shard in three places, all of which MUST agree with the arrays.
From 0.3.0 the `index.sqlite` blob is dropped (ADR 0102, #471): `manifest.json`
is the one copy it held, and a 0.3.0 release records the layout in the other two.

- `manifest.json` `provenance.dense.chunk_shape`, `.shard_shape` and
  `.compressor` (with `.zarr_format`), plus the per-array layout in
  `provenance.zarr_v3_conversion.layouts` for a converted release;
- the `dense` metadata blob in `index.sqlite`
  (`chunk_shape`, `shard_shape`, `compressor`, `zarr_format`), 0.2 only;
- the `data.zarr` root attributes (`chunk_shape`, `shard_shape`, `compressor`,
  `zarr_format`).

A **Hybrid** release's nested Dense Component is a Store Release with its own
manifest, its own `index.sqlite` (0.2) and its own root attributes, so it records the
same places itself: its `provenance.dense` MUST carry `chunk_shape`,
`shard_shape`, `compressor` and `zarr_format`, and the outer release's
`provenance.hybrid` MUST agree with them.  Leaving the layout only in the outer
`provenance.hybrid` leaves the component undescribed — the gap #248 closes.  A
component root that holds no Dense plane (a Ragged or Hybrid outer root) carries
no Dense layout attributes at all.

For 0.1.0 the same three places record the inner chunk alone (there is no shard)
and a `chunk_shape` is a *hint* the role policy clips to the array's dimensions;
the recorded-layout rule (§20) clips it the same way before comparing, so a small
store's build-wide hint is not a disagreement.

The per-variant chunking rule (§6) applies to the **inner chunk** of a sharded
array. In zarr-python 3 `Array.chunks` is the inner chunk and `Array.shards` the
outer shard; every read-unit rule MUST use `chunks`.

The optional Clumps of the 5e-8 tier (§18.1) live inside that tier's group, in the
tier arrays' own role and chunking, in a 0.3.0 release; no earlier format carries
them.

## 10b. Indexed Variant Subsets (optional, Dense)

An **Indexed Variant Subset** is a named, optional, rebuildable query index over
a caller-supplied set of canonical ALIDs (ADR 0061). It is **derived,
non-authoritative data**: it changes no association and no Analytical Metadata,
a reader that does not know about it still reads the primary planes correctly,
and it may be added, atomically replaced or removed in place without minting a
Store Release or moving `format_version` (§21.1). Deleting it leaves a valid
release whose ordinary queries are unchanged. It is therefore **not** the
"optional array, index, or sidecar" a compatible format change is made of
(ADRs 0038, 0041): those are content a reader may need to interpret
authoritative data.

The index content is **Dense-only**, covering both Observed-Only and
Reference-Completed Dense releases. Ragged stores already expose each Analysis as
a direct CSR slice and carry none. A Hybrid release is reachable from its root:
`build-indexed-subset <root> ...` resolves to `<root>/dense` and stores the group
at `dense/data.zarr/indexed_subsets/<name>`, indexing only that self-contained
Dense Component's on-panel variants and never unifying them with the Ragged
Overflow (issue #271). A Reference-Completed Dense index carries the per-cell
`imputed` mask and the subset `eaf_reference`, so it reproduces the release's
ordinary Association Status and frequency exactly (issue #266).

It is stored beside the other optional derived artifacts:

```text
data.zarr/
  rho/
  top_hits/
  indexed_subsets/
    <name>/
```

For a Hybrid release these paths are relative to `<root>/dense`; the shared
`data.zarr`, which holds only the Ragged Overflow and the merged top-hit cache,
never carries the `indexed_subsets` namespace. Discovery, removal, overview,
validation and the CLI accept the Hybrid root and resolve to the nested
component, while a direct nested-Dense path remains valid.

### Variant list and subset name

The input is one canonical ALID (§4) per nonblank line; a malformed, repeated or
non-canonical ALID fails the build, naming the line. ALIDs absent from the Store
Variant Table are permitted but counted and recorded, never treated as matches;
a list resolving to no Store variant is refused. The caller MUST supply the
list's Reference Assembly, and a mismatch with the release's
`reference_assembly` is refused because cross-Store Variant Identity is
assembly plus ALID (ADR 0061). For a 0.4.0 release the list is one CPRA per line
(§4.0): a line that is not normal by shape fails the build, naming the line and its
trimmed form, and so does an absent SNV or substitution line whose swapped alleles
name a Store row (§4.0's `swapped_alleles`): that is an ALID written REF-second, not an
absent variant.

On a Hybrid root, an ALID present in the shared union table but absent from the
Dense Component is an **overflow-only** request: it names a variant the release
carries at a Variant Index this index cannot address, so resolving against the
Dense Component alone would count it absent and silently drop it. `--overflow-only`
decides it. `refuse` (the default) MUST fail the build and name the ALIDs.
`skip` MUST leave them out of the subset and record `overflow_only_count` (the
number skipped, always written, `0` when none) and `overflow_only_sample`
(the deterministic first 20 in variant-list order) beside the absent count, and
MUST report both in the command's summary as `overflow_only` (`policy`,
`n_overflow_only`, `sample`).  The metadata key matches `absent_count`; only
the summary's field is `n_overflow_only`.  The skipped count is never folded
into `absent_count`: `absent_count` keeps its meaning of "the release does not
carry this ALID". The recorded counts MUST satisfy `requested_count ==
resolved_count + absent_count + overflow_only_count`, and a group recording
neither Overflow-only attribute is read as `0` because the builder that wrote
it could only refuse such a request. An ALID absent from the shared union
table as well keeps the counted-as-absent handling; the shared table makes the
two observable, and that is what licenses preserving the existing handling. A
direct nested-Dense build names only the Dense Component, so an off-panel ALID
there is absent-and-counted as before; a Dense release has no Overflow axis, so
there `--overflow-only` is accepted and has no effect.

A subset name MUST match `[A-Za-z0-9][A-Za-z0-9._-]{0,127}`. A leading `.` is
reserved so a name cannot collide with the `.{name}.tmp.*` staging groups or the
`.{name}.old` replacement directory of the atomic publication below.

### Arrays

`variant_index` is the subset's sorted, unique Store Variant Indices, shape
`(n_subset_variants,)`, `int32`; it is the subset's own axis order and the
Analysis-major planes below are indexed in that order (`order =
"analysis,variant"`). Its inner chunk is 65,536, clipped. The read seam and
validation require that storage dtype: a widened integer or floating-point axis
is refused rather than silently cast, because it could truncate or round a Store
Variant Index.

The statistic planes are **Analysis-major**: shape `(n_analyses,
n_subset_variants)`, so one Analysis is one row.

| array | when | inner chunk |
|---|---|---|
| `z` | always | `(1, 65,536)`, clipped |
| `se` | always | `(1, 65,536)`, clipped |
| `eaf` | when the release has an `eaf` plane | `(1, 65,536)`, clipped |
| `imputed` | Reference-Completed release of the 0.3 series or earlier | `(1, 65,536)`, clipped |
| `r2_pred` | Reference-Completed 0.4.0 release, in place of `imputed` (§15.1) | `(1, 65,536)`, clipped |
| `z_overflow_index`, `z_overflow_value` | declared fixed-point `z` | 200,000 |
| `se_coefficients` | declared `int8_residual` `se` | `(min(n_analyses, 1024), 2)` |
| `se_exception_index`, `se_exception_value` | declared `int8_residual` `se` | 200,000 |
| `eaf_baseline` | declared `int8_residual` `eaf` | 65,536, clipped |
| `eaf_reference` | when the release declares reference EAF | 65,536, clipped |
| `eaf_exception_index`, `eaf_exception_value` | declared `int8_residual` `eaf` | 200,000 |

The group carries exactly those arrays and no others, under the release's
declared `encoding` plus its Completion State: a `float16` `se` or a
`float32`/`absent` `eaf` has none of the side arrays its plan does not define,
exactly as §6a requires of the primary planes; a Reference-Completed release
always has `imputed`, a release declaring reference EAF always has
`eaf_reference`, and an Observed-Only release has neither. `imputed` is `uint8`
and MUST hold only 0 and 1. A 0.4.0 Reference-Completed release has `r2_pred` in its
place, copied cell for cell as `imputed` is, and judged by §15.1. On a 0.2 release (§10a) each plane's shard is one
Analysis row by 1,048,576 variants (16 inner chunks), clipped to the array, so
reading one Analysis never decompresses another's cells.

The inner chunk and shard of **every** array, not only the statistic planes, are
part of the format: each array's expected layout is derived from its `ArrayRole`
and shape through the store-array seam's policies (§10a), so no attribute records
it and none is required. On a 0.2 release every array MUST carry that shard; on
a 0.1.0 release no array may be sharded. A plane inner chunk or shard that spans
Analyses defeats the index's one-Analysis narrow read, and a per-variant side
array off the format's layout is the same class of silent divergence; both the
read seam and validation refuse them.

A cell's flat position in an Analysis-major plane is `analysis *
n_subset_variants + subset_slot`, and a side table is keyed by it. The index
copies the primary planes' stored **codes** and re-keys their side tables into
this layout, so a decoded indexed cell is identical to the authoritative primary
cell rather than a re-encode of a decoded value. `eaf_baseline` is the release's
own per-variant baseline restricted to the subset's variants -- not one
recomputed from the subset, which would decode a single-Analysis variant to its
own value. `imputed` is copied cell for cell, because Association Status is a
per-cell fact and never an Analysis-level one; `eaf_reference` is the release's
own per-variant panel frequency restricted to the subset's variants. Decoding an
imputed cell substitutes that panel frequency through the same codec the primary
plane uses, so an imputed cell reads the panel's value and an observed cell whose
source reported none stays absent (ADR 0037 §4).

**The build** (`build-indexed-subset`, #599) runs on every CPU the process may use unless
`--n-workers N` says otherwise, each pool capped by a quarter of available memory; what
it writes does not depend on the count. The planes are copied a unit a worker: one output
shard of subset variants (an output chunk on a 0.1.0 release) by a tile of Analyses that
is a whole number of the primary plane's inner chunks along the Analysis axis, never
fewer than one, so each primary inner chunk the subset's rows touch is read once.
`--band-cells` bounds a unit at `max(band_cells, physical write unit x primary inner
chunk width)` cells. Each side table is read a window of `EXCEPTION_TABLE_WINDOW`
entries a worker; each worker re-keys its window and sorts it by key, stably, and spills
it beside the staged group. The parent then merges the runs a range of keys at a time,
each range holding at most one window's entries, and streams them into the table's one
shard, a compressed inner chunk at a time. The parent's share is bounded whatever the
subset's size, and the table is the one a whole-table re-key gives.

### Attributes

A published group self-describes; validation rejects a group missing any of
`indexed_subset_schema` (`1`), `indexed_subset_name`, `statistic_profile` (`full_statistic`),
`encoding` (the release's block, §6a), `reference_assembly` (normalised),
`source_store_id`, `source_release_id`, `source_format_version`, `n_analyses`,
`n_subset_variants`, `input_sha256` (the variant list's bytes),
`requested_count`, `resolved_count`, `absent_count`, `overflow_only_count`,
`overflow_only_sample`, `builder_version`,
`created_at` and `order` (`analysis,variant`). `overflow_only_count` is the
number of requested ALIDs present only on a Hybrid release's shared/Overflow
axis that a `--overflow-only skip` build left out (`0` when none were, and on a
Dense release, which has no Overflow axis), and `overflow_only_sample` is the
first 20 of them in variant-list order; a group written before the option
existed records neither and is read as `0` (ADR 0065). On a Hybrid release the
`source_store_id`/`source_release_id`/`source_format_version` attributes record
the nested Dense Component, the self-contained release the index physically
belongs to and the one the read seam validates it against.

*24 Nov 2026 (#472).* `ogdb rewrite-release` carries a subset to the release it
derives (§21.4, [ADR 0105](../adr/0105-format-0-3-0-variable-length-alid-sidecar.md)).
It changes no Store Variant Index and no stored code, so the subset holds the same
cells; it writes the new release's `release_id` into `source_release_id` and its
`format_version` into `source_format_version`, and keeps every other attribute. So
after a rewrite `builder_version` and `created_at` still describe the subset's
original build, not the rewrite, and `source_release_id` names a release the subset
was not built from. `subsets.indexed` then compares every decoded cell with the
release's primary planes, and a subset already stale on the source is refused.

A regenerated `overview.html` lists every published subset: the name, the
requested/resolved/absent/Overflow-only counts, the input checksum, the
Reference Assembly and
the build provenance are read from the group's own recorded metadata, while the
physical size is computed from the group's files at render time (it is not
recorded as an attribute). A named directory that cannot be read, whose
recorded `indexed_subset_name` disagrees with its directory name, or that fails
the structural read seam (§10b: schema, profile, order, counts, exact array set,
dtypes, shapes and in-range Variant Indices, but no decoded-value comparison) is
surfaced as an invalid entry rather than silently omitted or relabelled, and is
**not** also listed or counted as a valid subset. A structural probe that cannot
read the store metadata it needs (a missing or corrupt `manifest.json`) is
treated the same way, so one unreadable release envelope cannot abort the whole
page. The page presents these facts and is not a second source of truth (§1).

### Lifecycle

Generation follows ADR 0043's isolation and publication rules at the
named-group level: it creates the `indexed_subsets` namespace group under a
lock on `data.zarr`, writes into an invocation-unique `.{name}.tmp.*` sibling,
validates the complete staged group (structural invariants and the small side
tables exhaustively, a bounded deterministic decoded sample otherwise; §10b),
takes a release-local advisory lock on the
namespace, re-checks the destination under it, and publishes by rename. A
failure discards only that invocation's temporary group; an existing published
group is preserved byte-for-byte after any failed replacement. Two same-name
no-overwrite builds yield one winner and one loud failure; different names do
not delete or publish one another's work.

Removing a subset takes the same namespace lock and renames the group aside
before reclaiming its bytes, so a removal can never interleave with a commit of
the same name and a reader never sees a half-deleted group. The published name
disappears atomically; a `.{name}.old.*` directory left by an interrupted
removal is inert and is rejected by validation until it is cleaned up. A
removal beneath consolidated metadata is refused before the rename, because the
record would keep listing the removed group and the next open would read it.

The 0.2.0 converter (§21.4) does not carry this namespace: it refuses an array
or group it cannot name a role for, so a release holding an Indexed Variant
Subset must have it removed before conversion. That is safe -- the index is
deletable derived data -- and the refusal is loud rather than a silent drop of
an artifact the user built.

### Query

A selected-Analysis query may name a published subset
(`query-analysis STORE ANALYSIS_ID --indexed-subset SUBSET_NAME`, ADR 0061,
issue #265). It returns the same parallel arrays, with the same meanings,
dtypes, allele orientation, finite Z/SE filtering and Store ordering as
filtering the ordinary selected-Analysis result to the subset's Variant
Indices; beta and p-values remain derived from the returned Z and SE exactly as
they are without a subset. Every subset covers every Analysis, so there is no
partial-Analysis answer.

On a Reference-Completed release the result carries the same `association_status`
values (`observed`, `imputed`, `missing`) and the same allele orientation as the
ordinary path, because the index decodes the same stored codes through the same
`imputed`/`eaf_reference` dependencies. Imputed associations are included by
default, `observed_only` excludes exactly them, and the paired Z/SE finite rule
excludes missing cells. The mask is per cell: an Analysis left observed-only by
the ancestry-match filter reads its own observed cells correctly from the index,
and no completion state is inferred from another Analysis.

A reader MUST refuse an unknown, staging, incomplete, stale, invalid or
unsupported subset by name, naming the Store it belongs to, rather than fall
back to the authoritative planes: the selector is a request for the indexed
path, and answering it from the primary matrix would silently return the slow
path's result while appearing to be indexed. The named subset is resolved and
structurally validated **before** the Analysis ID is resolved, so a typo'd,
stale or corrupt selector always fails even when the Analysis ID is also unknown;
a *valid* subset with an unknown Analysis ID raises `UnknownAnalysisError`, as the
ordinary read does (§19, #474).
Before decoding any value, independent of whether `validate` has been run, the
read path re-checks the declared name, schema, profile and `order`, the declared
Analysis and requested/resolved/absent/Overflow-only counts, the exact array set, every plane's
declared dtype and shape, the `int32` storage dtype of `variant_index`, every
array's inner chunk and shard against the format's role policy, and that
`variant_index` is non-empty, sorted, unique and in bounds `[0, n_variants)`. A malformed encoding block is refused as a malformed
subset rather than allowed to raise a decode error. An entry that is not a
readable Zarr group -- a plain directory, an array, or metadata a reader
cannot parse or validate -- is refused the same way, not left to leak a zarr,
JSON or ValueError exception through the facade. For a Reference-Completed
index it also reads the mask's dtype from its metadata and checks the column of the
Analysis being decoded -- in the 0.3 series and earlier, that `imputed` holds only 0 and
1; in 0.4.0, that `r2_pred` is `uint8` and holds 1 to 254 only on cells with Z and SE
present and 255 on every other, code 0 being invalid (§15.1) -- before
any value, Association Status or `observed_only` filter is derived from it: a
float or out-of-domain mask would otherwise be read as imputed by the frequency
substitution and as observed by Association Status at the same time. It does
not compare the mask's or `eaf_reference`'s content against the release --
`validate` does that. It does NOT re-derive
decoded values or side-table internals -- that is `validate`'s expensive job --
and cannot detect an in-range Variant Index shift while identity and bounds
hold. A subset on a Ragged release is refused, because Indexed Variant Subsets
are Dense-only. On a Hybrid root the selector is served by the nested Dense
Component's index: the result's panel-local `variant_index` is remapped through
`dense_to_shared.npy`, the Ragged Overflow is never read or appended, and an
unknown, stale or corrupt selector still fails loudly rather than falling back
to either ordinary path. When no subset is named, selected-Analysis behaviour
is unchanged and no indexed-subset state is consulted at all.

## 11. Ragged layout

Ragged layout stores Analysis-specific association sequences referencing the Store Variant Table.

Each retained association row contains at least:

```text
analysis index or analysis offset
variant_idx
z
se
```

`z` is encoded as §6a declares, with its overflow arrays
(`data.zarr/ragged/z_overflow_index`, `…_value`) keyed by the association's
ordinal in the concatenated CSR arrays.

The CSR is analysis-major: `data.zarr/ragged/offsets` bounds one contiguous
segment per Analysis, and within every segment `variant_index` MUST be
**strictly increasing** — a repeated `variant_index` is two associations at one
variant of one Analysis, which `(variant, Analysis)` resolution cannot tell
apart. The ordering is a format invariant, not a builder convention: a reader
locates a `(variant, Analysis)` pair by binary-searching that Analysis's
segment, and a segment out of order would answer with a plausible, wrong row
rather than an error. Validation therefore checks the ordering on every
release, including ones this build did not write (§20).

`eaf` (ADR 0036) is an optional fourth parallel array (`data.zarr/ragged/eaf`,
`float32`), aligned with the CSR `z`/`se` and absent when no Analysis in the
release carries a frequency. A BESD build stores the `.esi` frequency there
only when asked (`--store-esi-eaf`, §9.1, ADR 0067); without the flag it stores
none, whatever the `.esi` reports.

`n` (ADR 0067) is an optional fifth parallel array (`data.zarr/ragged/n`,
`uint32`, §6a), present exactly when the `encoding` block declares it, and
written only when the build is given a per-association sample size (§8). The
top-hit indexes do not carry it; a top-hit query resolves each hit to its CSR
cell for `n`, as it does for `eaf` when an index carries none.

A Ragged build standardises its standard errors from the same manifest, and in
the same place, as every other builder (§7, ADR 0084): `build-ragged-besd` and
`build-ragged-ssf` divide each Analysis's `se` by its `original_sd` before the
association is encoded, record that `original_sd`, and store `z` as the source
gave it. A Ragged SSF Release built before issue #366 corrected this records the
manifest's rescaling `original_sd_method` with a blank `original_sd` while
holding the source's own standard errors; `validate` fails it (§7a), and it is
rebuilt or repaired rather than read as SD Units.

### 11.1 The variant-centric index (`ragged/by_variant/`)

In the 0.2 series, every Ragged component (a Ragged Store Release or a
Hybrid Overflow) MUST carry a variant-centric index at `ragged/by_variant/`
(ADR 0060). It is **required**: an absent index is refused by the query facade
and fails validation, and builders always write it. Its presence is recorded
in `provenance.ragged.by_variant` (`{"group", "n_axis", "n_rows"}`). It holds
one row per association of the Analysis-sorted component, ordered
`(variant_index, analysis_index)`, so a variant's rows are contiguous:

| array | dtype | contents |
|---|---|---|
| `offsets` | int64 | `n_axis + 1` row offsets on the component's own variant axis (the shared axis for a Hybrid Overflow); `offsets[v] == offsets[v+1]` for a variant the index does not cover |
| `analysis_index` | int32 | the Analysis of each row |
| `z`, `se` | the component's `z`/`se` dtypes | the same stored codes, re-keyed |
| `eaf` | the component's `eaf` dtype | the same codes, re-keyed; present only when the component has an `eaf` array |
| `imputed` | uint8 | the imputed mask, present only when the component has one |
| `r2_pred` | uint8 | the same score codes, re-keyed; in place of `imputed` on a 0.4.0 Reference-Completed component (§15.1) |
| `n` | uint32 | the same per-association sample-size codes, re-keyed; present only when the component has an `n` plane (ADR 0067) |
| `z_overflow_index` / `_value` | int64 / float32 | the re-keyed `z` overflow table |
| `eaf_exception_index` / `_value` | int64 / float32 | the re-keyed EAF exception table |
| `se_exception_index` / `_value` | int64 / float32 | the re-keyed SE exception table, under `int8_residual` |

The per-variant `eaf_baseline`, `eaf_reference` and the `se_coefficients` are
**shared** with the Analysis-sorted plane, never duplicated: only arrays keyed
on the flat cell position are re-keyed. `imputed` and the exception tables move
with the rows because a decode cannot reconstruct them from the
Analysis-sorted component (the duplicate does not preserve the source's CSR
ordinal). `analysis_index` and not `variant_index` is the per-row key: the
row's variant is implied by the offsets, and storing it would duplicate the
Analysis-sorted `variant_index`.

A query reads it through the analysis-sorted component's own layouts: the
`ragged/by_variant/offsets` array takes the `RAGGED_PER_VARIANT` role with a
**1,000-element inner-chunk hint** (it is read a variant at a time), the cell
sequences the `ASSOCIATION_SEQUENCE` role, and the re-keyed tables the
`RAGGED_EXCEPTION_TABLE` role. The hint is a fact about the path, so the
converter and the builders reproduce the same inner chunk.

Ragged layout is used when Analyses do not share one dense source variant axis, or when Association Coverage is narrower than `gwas` and cannot be represented as a Dense matrix (§2a, ADR 0064).

For Observed-Only Ragged stores, absence from an Analysis sequence means the association is not retained by that Store Release.

A Ragged store's Analytical and Attribution Metadata lives in `analyses.tsv`, the same schema §7a defines for every layout (ADR 0034) — not a layout-specific `index.sqlite` table, and not a second, tabix-indexed positional side-file either: an earlier draft of this section allowed such a side-file over `analyses.tsv`'s `trait_chr`/`trait_bp` columns as a query-acceleration structure, but issue #69 retired it before it shipped in favour of scanning `analyses.tsv`'s own columns directly (`range_by_analysis()`), so a Ragged Store Release's envelope (§1, §20) has no such file.

## 12. Reference completion model

Reference Completion is an optional build phase that produces a new Reference-Completed Store Release from an Observed-Only source release.

Reference Completion exists to avoid query-time LD proxy lookup and reduce missingness by filling gaps once at build time.

Reference-Completed releases MUST:

- declare an LD Reference Panel;
- declare a Reference Completion Method;
- expose Association Status;
- produce both Z and SE for imputed associations;
- record Reference Completion Quality at LD-block-by-Analysis granularity;
- preserve observed associations not present in the Reference Variant Set.

There is no Z-only completion mode.

Completion preserves every observed association exactly: a source-observed cell has the same decoded Z, SE and EAF in the Reference-Completed release and is not marked imputed, and no source-missing cell is observed in it. In a Hybrid release a Dense cell becomes observed only as a crossover, a source Overflow association moved into the Dense Component when the LD panel extends its axis; it holds what that component's own codec gives for the source value. `check-observed-view` (§20.4) re-derives that from the two releases' arrays.
A `completion_quality` row is its block's **attempts**, as completion made them, and
nothing rewrites it afterwards. An attempted cell is held imputed, held missing,
overwritten by an observation (a Hybrid crossover), or superseded by a missing row
the source stored and completion carried (Ragged, ADR 0036). A Hybrid's Dense
Component records how many attempts its crossover overwrote, per Analysis, in
`provenance.completion.crossover_overwritten` (`n_imputed` and `n_missing`, one
non-negative integer per Analysis; absent where there is no crossover, which a splice
therefore reads as zeros for each of that side's Analyses; a record held as null or
holding anything but a non-negative integer per Analysis is refused, not read as zeros
(#579); a 0.4.0 one adds
`n_below_floor`, of the missing ones those skipped below the Analysis's observed MAF floor,
#565). (Superseded 28 Nov 2026, #362: #307
had the crossover remove the overwritten attempt from each owning block's row. That
could not be done right where blocks overlap, since a block's row records counts and
not which cells it attempted, and it is not done.) What the release holds is judged by
`analyses.tsv`'s totals, below.

A cell two LD blocks fill is one imputed cell: fills that agree are one, and fills
that disagree are all dropped (ADR 0072); in a 0.4.0 completion fills agree only when their Z, SE and `r2_pred` code are all equal. A cell two blocks attempt is in both
blocks' rows, so the rows' `n_imputed` and `n_missing` can sum to more than the
Analysis holds (a dropped fill is counted imputed by each block that made it).
`analyses.tsv`'s `completion_n_imputed_total` and `completion_n_missing_total` are the
cells the release holds, counted where completion wrote them, from the final planes,
and so is the `eaf_scope` derived from the imputed total (§20.0
`completion.imputed_total` and `completion.missing_total`, issue #362). Their
definitions:

- `completion_n_imputed_total` is the cells the imputed mask marks.
- A Dense release's `completion_n_missing_total` is **exactly** the missing cells the
  release holds on rows off the LD panel, whatever their cause: cells no source
  observed, and a source cell left out for an SE above 65,504, which
  `n_missing_se_out_of_range` also counts, in its own column. (Before #362 the second
  kind was not in it.)
- A Ragged release's `completion_n_missing_total` is the rows completion added and left
  missing. It excludes a missing row the source stored and completion carried (ADR
  0036), which the release cannot tell from a failed attempt, so it is held to a bound:
  a non-negative integer no greater than the missing rows the release holds.

A 0.4.0 completion also records, per Analysis, its observed MAF floor and the targets its
blocks skipped below it (§12.2): `completion_observed_maf_floor`, the floor as the
shortest decimal text that reads back as the same 64-bit float, blank where the Analysis has
none or was not completed; and `completion_n_below_floor_total`, the targets it skipped,
each counted once, as `completion_n_imputed_total` counts a cell two blocks fill once. Each
block's `completion_quality` row counts its own skips, as `n_below_floor`, which are
attempts, as its other counts are: a target overlapping blocks all skip is in each one's
row, however many blocks own it, so the total is no greater than their sum and no less than
the largest row's, and equals the one row's where an Analysis has one; each less the skipped
cells a Hybrid's crossover overwrote (`crossover_overwritten.n_below_floor`). A shared
endpoint (ADR 0072) is attempted, so skipped, only by the block that owns it. A skipped
target holds nothing of its own: a Dense or Hybrid Dense Component cell stays the missing
cell it was on a panel row, unscored (`r2_pred` 255), and a Ragged release adds no row
there, so it is in neither `completion_n_missing_total`; a missing row the source stored
there is carried as it stands (ADR 0036), and the target is still a skip. Nor is it a failed
imputation: a Dense release's `n_missing_imputation_failed` counts the panel-row cells left
missing less the skipped ones (#565 fix round 1). The CLI summary states the skips apart,
as `n_below_floor`, the totals summed; a 0.3 completion's summary has no such key, and
is as it was. So `analyses.tsv` carries
each Analysis's floor and its skips, and the quality rows and the summary carry skip counts
but no floor (ruling 5, as built). A Hybrid's crossover over a skipped cell takes it off the
Analysis's skip total, as it takes a failed one off `n_missing_imputation_failed`; the
row keeps it among its attempts. The table's row gains `n_below_floor INTEGER NOT NULL`
after `n_missing` in a 0.4.0 completion, and a 0.4.0 table without it is refused (§20.0
`completion.quality_table`); a 0.3 completion's table and `analyses.tsv` have neither
column, and are unchanged.

So that each (Analysis, LD block) can be audited (#587), a 0.4.0 completion's row also
records, after `n_below_floor`, `n_observed INTEGER NOT NULL`, the Analysis's observed
tags in the block, every one of which its fit was given, and `r2_pred_scoring TEXT`, how
its fills' `r2_pred` was scored: `exact` (the score above, on the fit's own components;
the only method there is) wherever the block's fills were scored, and NULL where none
was (fewer than four tags, a fit that failed its gate, or nothing to fill). A row with
imputed cells and no method, a method no completion writes, a scored row with no
observed tag, a negative `n_observed`, or one audit column without the other is refused
(§20.0 `completion.quality_table`). A table written before #587 has neither column and
is read as it is: those releases record no audit, and a splice into one leaves the added
rows' audit columns out, with a warning.

A Hybrid's
crossover takes each cell it overwrites off the totals and the manifest's counts once,
from the cell's status as its band write coded it, before the crossover replaced it, and
derives `eaf_scope` again from what remains. Since #593 the Hybrid gives the Dense pass
its crossovers, placed on the completed axis before any LD block runs (so a crossover N
with no `n` grid column, or a crossover on a row the source's Dense grid holds, is refused
before the fit), and each band write writes its crossovers' cells in the one write of its
shards; the pass then builds the Dense Top-Hit Index and counts once, from the final
cells. Before #593 the Hybrid folded them in afterwards, rewriting each touched shard
and building the index a second time; the release is the same. The decoded Overflow and the
placed crossovers are kept as files in the staging, outside the release, read a window at a
time; the staging is published only once they are removed, and a completion that cannot
remove them fails, publishing nothing.

The one exception is an association whose SE is above 65,504 (§15, issue #338),
which only a source before format 0.2.3 holds. Completion does not carry it: a
Dense cell is written missing and unflagged, a Ragged row is not written, and a
Hybrid crossover is not written, so its Dense cell keeps what Dense completion put
there, imputed or missing. A fill whose SE is above 65,504 is left missing where
candidate fills become the release's, so its block's `completion_quality` row
counts it missing, not imputed. Completion records both per Analysis
(`provenance.completion.se_out_of_range`) and adds them to the count it carries
forward (§7a); `check-observed-view` holds the completed count to exactly that.
Completion fits no SE model (ADR 0078), so an Analysis left with fewer than two
SEs under a residual plan is coded against its source's model like any other.
A completion of a 0.2.2 source is stamped 0.2.3 (§21.3).

### 12.1 The panel a completion records

`provenance.completion` names the LD Reference Panel the completion read, and
every Dense, Ragged and Hybrid completion writes the same five fields (Hybrid
copies them up from its Dense Component, which read the panel):

| Field | Meaning |
|---|---|
| `ld_panel_id` | The caller's `--ld-panel-id` when given (an empty one is an error); otherwise `sha256:` and the first 16 hex digits of `ld_panel_digest`. Never a constant. |
| `ld_panel_id_source` | `caller` where `ld_panel_id` was given, `digest` where it was derived. |
| `ld_panel_path` | The panel root as the caller spelt it, not resolved or normalised (the CLI's `--ld-panel ./panel/` is recorded as `./panel/`); a resumed completion records the same spelling. |
| `ld_panel_digest` | The sha256 defined below. |
| `ld_panel_ancestry_dir` | `ld_panel_path/<ancestry>`, the directory the blocks were read from. |

A completion is asked for its panel as one `PanelSource`: the root as given, the ancestry and the caller's optional name. Its other tuning (`min_cor`, `thresh`, `release_id`, `n_workers`, `overwrite`) is one `CompletionOptions` `max_components`, where it is set, caps the eigenvectors each block's fit keeps below `thresh`'s count; a completed release records it as `provenance.completion.max_components`, and one without the key kept every eigenvector `thresh` asked for (stores#601).

**The digest** is the sha256, over the text of one record per input file, in the
order completion reads them, of `<path relative to <panel>/<ancestry>>`, a line
feed, the file's size in bytes, a line feed, the file's own sha256 in hex and a
line feed. Every input is hashed whole. The inputs are every file a completion
may read, and no other file under the directory. One enumerator names them
(`opengwasdb.model.ld_panel_files.panel_input_files`), and the block loader, the
EAF reader and the digest all take their files from the parts it is built of:

1. For each chromosome directory `list_chromosomes` finds (a link to one is followed), in its sort order, and in each, in file-name order, every `*.tsv` (the EAF reader opens all of them, whether or not a block loads from it, and what it reads becomes `eaf_reference`), each followed by its `.ldeig.npz` and its `.unphased.vcor1.gz`, each if it exists, and, for a 0.4.0 completion of a panel keyed on read, its `<block>.provenance.json` if it exists. The `.unphased.vcor1.gz` is hashed whenever it exists, though the loader reads it only where the `.npz` is missing or unreadable: a file completion may read is an input. A block's `.provenance.json` is read only by a 0.4.0 completion, for the block's sample count (§12.2), so it is an input of a 0.4.0 completion only: the enumerator lists the inputs of the completion's format, and its digest and the inputs its checkpoint binds (below) are of that one list. A 0.3 completion's inputs, its checkpoint's record of them and its digest are those it had before 0.4.0 read the provenance, so an edited `.provenance.json` changes nothing a 0.3 completion records. Its block checkpoints carry each fill's score code (format 4, ADR 0116), so a 0.3 checkpoint written by a version before this one (format 3) is refused by name, and the completion restarts. `ld-panel-digest` prints the 0.4.0 digest when given `--byte-genome`.
2. Then `indel_reference.tsv.gz`, `indel_reference.tsv.gz.tbi` and `indel_reference.json` in the ancestry directory, each if it exists.
3. Then a CPRA-native panel's `cpra_panel.json` (§13.3), if it exists.

A completion against a CPRA-native panel (§13.3) also records, from its `cpra_panel.json`,
`ld_panel_format` (`cpra_native` and its version), `ld_panel_sequence_digest` (the Byte Genome
the panel was generated on, which is the release's own; `completion.ld_panel_genome`, §20.0) and
`ld_panel_sources` (each source Store's `kind`, `id`, `digest` and `location`, and `n_blocks`,
the blocks whose LD it gave), from the `cpra_panel.json` the panel's one gate verified when the
completion started (§13.3), never read again through the caller's path. A Hybrid repeats the
three in its release record. A completion against a panel keyed on read records none of them.

One changed byte of an input therefore changes the digest; a file under the
directory that is not an input (a log, an `.rds`) does not. The digest is of
bytes: a panel copied byte for byte keeps it, and one regenerated from the same
samples, whose archives carry the time they were written, takes a new one.
Measured with 16 reading threads: the HGDP+1kGP EUR panel (37 GB, 2,717 files) takes
5 s with its files cached, and the UKB EUR panel (337 GB, 4,074 files) 42 s.

Dense resolves the supplied panel root once and uses that root for hashing and
all block reads. Dense also checks that the inputs and the directories it
traverses keep the same file identity from hashing through the last panel
read. The checkpoint records this check while reads are in progress. A change
detected during completion or its resume checks requires restarting the
checkpoint even if the original panel is restored. An inconclusive panel I/O
failure retains the active check. After such a failure or an abrupt
interruption, resume requires the recorded file identity as well as the
content digest before reusing any results. If executor shutdown is interrupted
and a block worker's outcome is still unknown, Dense requires a restart
because that worker may already have detected a replacement.

The `build_params.json` of a Dense or Ragged checkpoint is written first, and
the digest is added to it atomically once computed. Resume verifies the
recorded digest against the panel. A 0.4.0 completion's checkpoint also records
what its fit reads of the source's Analysis table, `analysis_sample_sizes`: each
Analysis's `analysis_id` and recorded `sample_size`, as written, in `analysis_index`
order, and their SHA-256. Its fills were fitted, scored and scaled at those reference N
(§12.2), so a resume whose table records others, a blank filled in or moved included, is
refused, naming each Analysis whose `sample_size` changed, and the completion restarts;
so is a checkpoint that records none. A 0.3 completion's fit reads no `sample_size`, and
its checkpoint records none. A 0.4.0 checkpoint likewise records its fills' observed MAF
floors (§12.2), `analysis_observed_maf_floors`: each Analysis's `analysis_id` and floor
as `analyses.tsv` writes it (blank for none), in `analysis_index` order, and their SHA-256;
and each Analysis's largest stored N, its reference N (§12.2), `analysis_largest_sample_sizes`,
in the same form. Both are read once, before any block runs, and a resume reads them back
from the checkpoint and derives neither from the source again (#599): the checkpoint also
binds the source's identity, so what was derived from it is what it holds. A checkpoint that
records either for other Analyses than the source's, or not at all, is refused by name; so
is one whose record no longer matches its own SHA-256 (edited). A 0.4.0
block checkpoint also records each (Analysis, block)'s skips, `q_nfloor`, and a resume
refuses one without them, by name; a 0.3 block checkpoint records none, and resumes as it
did before #565. A checkpoint with no digest can recover by
hashing and recording the panel while it contains neither prepared CPRA
snapshots nor completed fills. Either artifact needs the digest of the panel
that produced it.

**Resuming a Hybrid completion** (#569). A 0.4.0 `complete-hybrid` checkpoints its Dense
pass beside the Hybrid's destination, at `.{name}.checkpoint`, not in the staged release
an interrupted completion discards, and keeps it until the Hybrid is published. Its
`build_params.json` is the Dense pass's, as above, with the dbSNP files the pass pins and
`hybrid_completion`: the Hybrid source's path and identity (its ids and its manifest's
SHA-256), the destination, `overwrite` and any `--increment-of`. The floors it binds are the
whole Analysis's, its Overflow's observations included (§12.2): the source's recorded
`observed_maf_floor` where it records one (#568), else derived over both components as at
the start: the Dense Component's by a pass over its grid, the Overflow's in the Overflow's
one decode (#593). `complete-hybrid-resume CHECKPOINT_DIR` resumes it: it reopens what the
checkpoint records, refuses by name a changed Hybrid source, dbSNP file or Increment pin,
then resumes the Dense pass by the Dense resume's own checks (its component, its Analyses'
sample sizes and floors, its panel) and from its checkpointed blocks, and
runs the Hybrid's own phases, the crossover records and the Overflow carry-through, as the
uninterrupted completion runs them, to the same release.

**Resuming past the blocks** (#594). The checkpoint also records the work after the blocks,
in `finalisation/`, and keeps the staged release it was written into. A unit is recorded
once everything it wrote is on disk, as a marker naming every file of the staged release
with its size and mtime; the units, in order, are the Dense merge (its axis files, empty
planes, fill shards and quality rows), each Dense band (every plane's whole shards of its
rows, recorded by the worker that wrote it, with the band's counts and side-table
entries), the band write (the side tables), the Dense records (the manifest; the fill
shards removed), the Dense Top-Hit Index and its counts, and the Hybrid's own phases as one
unit (the crossover records, the shared Variant Axis and map, the rebuilt Overflow and its
indexes, the root manifest and `analyses.tsv`, the Dense copies dropped). The record
(`finalisation/record.json`, format 2) also holds, in `finalisation/source.json`, what the run
that began it found of its source before reading any of it: every file of the source release
outside its Dense Component, but its manifest (held by its SHA-256), with its size and mtime.
A format 1 record is refused, and resumes from its blocks once `finalisation/` and `staged/`
are removed. A resume adopts
the staged release -- moved into the checkpoint, at `staged/`, when the run failed with an
exception; left beside the destination, and moved there, when it was killed. The record
names the staging directory a resume adopts into before the release moves there, so a kill
on either side of that move leaves it where the record says; a record naming anything but a
staging directory of this destination is refused, and nothing it names is moved. It reuses each
recorded unit and band, checked by `stat` and never read back or written again -- a band's
record is read back for its counts alone once the side tables are written -- and replays
only the unit it was interrupted in: what it created is removed, what it changed is put
back from the copy taken before it ran, and what it set aside is moved back; then every
file the last marker recorded must be there as recorded, the fill shards alone excepted when
the Dense records' unit is replayed (it deletes them, and nothing published holds them). The
Hybrid's unit deletes nothing: the Dense copies it drops are set aside. A band in
flight is written again whole, its crossovers with it, so every crossover is still written
once into the release published, and the Dense Top-Hit Index built once. A resume that
finds every unit recorded publishes the staged release only once each of its files is as
the last marker recorded it, its parameters, package version and record format are those
the record was made under, and the record holds the bindings such a resume does not make
again (the completed axis, its Analyses and the crossovers' count, each made from the
inputs it checks); it decodes the Overflow again only for a source built before #568,
whose Overflow floors it must derive to check them. The resume runs
every check above first, holds the source's files to `source.json` by `stat` -- the
Overflow's shards among them, which a resume that publishes a finished release does not
decode -- and holds the record to the inputs it was recorded under (every parameter in
`build_params.json`, the package version, the code itself, the record's format, the
completed axis and Analyses, the number of crossovers). The code is a SHA-256 of every file
of the `opengwasdb` package by its path in the package, its size and its bytes (compiled
bytecode excepted), taken once a process: an editable checkout switched to other code keeps
its installed version, and is refused all the same, while the same code installed elsewhere
is not; any change to the package refuses a resume, as another version does. The digest is
of the code the process runs, not of whatever its files hold when first asked: the package's
files are listed by size and mtime as the finalisation's writer is loaded (with
`completion.hybrid_checkpoint`, which nothing outside a completion imports), and the digest
is read only while they are as listed. A finalisation is neither opened, begun, any unit of
it recorded, nor its release published once they are not -- a checkout switched after the
writer was loaded, before the run or as it imputes its blocks -- and the run is refused
(`ImplementationChanged`): run it again in a fresh process, which resumes its checkpoint. That
check is a `stat` of each file, about 350 (2.5 ms), made at those points and never per band; a file
changed with its size and mtime put back is not seen, nor a switch while the package is still
being imported, before that module. A known, accepted limitation (owner, 21 Dec 2026):
Python takes a module's cached bytecode as current while its source keeps its size and the
whole second of its mtime, so a source file rewritten at the same size within the second its
bytecode was cached runs as the old code under the new digest, and a resume can mix the two
implementations. The LD blocks stay bound by the package version alone
(#569). A change, a
source file gone, new, or of another size or mtime, a missing or changed staged file, a torn
band record or a marker out of sequence is refused by name, naming the recovery -- remove
the checkpoint's `finalisation/` and `staged/` to resume from its blocks, or restart with
`--overwrite`. That is also the recovery after a host crash, since shards are not fsynced
(the record's own files are). A checkpoint without `finalisation/` (#569, or one killed
before its merge was recorded) resumes from its blocks as before. One run works a
destination at a time: `complete-hybrid` and `complete-hybrid-resume` each take an
exclusive, non-blocking lock on a file beside the checkpoint (`.<name>.checkpoint.lock`)
before anything may discard a checkpoint (`--overwrite`), and hold it until their own
checkpoint is removed once they publish; a second run for that destination, however its
checkpoint is spelt, is refused at once. A resume locks the destination its checkpoint is
named for before it reads the checkpoint, and reads it once, under the lock: a checkpoint
not named `.<name>.checkpoint`, or whose record names another destination, is refused; a
checkpoint given through a symlink is resolved once, and the directory it resolves to is the
one read, adopted and removed once the release is published (the link is left). Every worker
a run forks is joined before it hands back its staged release or lets go of its destination,
however the run ends -- an exception, Ctrl-C as it takes a band's result -- the work in
flight finished first; and that join is not cut short: Ctrl-C while a pool joins its workers,
a second as a run waits on the workers its first left at work, is held back, logged, until
they have exited, then raised through the handler the caller had (the main thread's alone; a
handler of `SIG_IGN` or `SIG_DFL` is left as it is). A known, accepted limitation
(owner, 21 Dec 2026): a second Ctrl-C delivered in the instant before that hold is installed
reaches the caller's handler, and the staged release can be handed back before a worker
still at work has exited. SIGTERM or SIGKILL stops the run at once,
its workers with it, and its staged release stays where its record names it. The lock goes with its holder's process and with
the last of the forked workers that could still write: on Linux those workers are killed
with their parent (`PR_SET_PDEATHSIG`), forked as their pool is made, on the thread that
makes it, whether a caller runs the completion on its main thread or another, so a run
killed outright, SIGKILL included, frees its destination at once. Its holder removes the
file as it lets go, unless a process it forked still holds the lock, in which case the file
is kept and the destination held until that process exits. A
checkpoint whose release was published but not removed is refused as spent. The release is
published only by the staging commit, whole, and holds nothing of the record. Once the record
is begun, a failure anywhere -- the commit's included, as when another release was
published at the destination meanwhile -- keeps the staged release: moved into the
checkpoint, or, where that move fails, left where the record names it; it is never
deleted.
`complete-hybrid` refuses to start
where that checkpoint exists: resume it, or discard it with `--overwrite`. A completion
claims its checkpoint by renaming a staged directory that already holds `build_params.json`
into place, so a second invocation that finds the checkpoint claimed after its own check is
refused, and the first's checkpoint is kept; only `--overwrite` discards one.
`complete-dense-resume` refuses a Hybrid's checkpoint by name, since it would publish the
Dense Component alone, without the crossover or the Overflow: it names
`complete-hybrid-resume` for one that records `hybrid_completion`, and, for a Dense pass
checkpoint left in a staged Hybrid release by a version before #569 (or by a 0.3
completion, whose pass still checkpoints there), says to run `complete-hybrid` again. A 0.3
Hybrid completion has no resume.

`completion.ld_panel` (§20.0) judges the fields on a completed release.

### 12.2 The precision of an imputed cell (0.4.0)

*Introduced in 0.4.0* (epic #556, ADR 0116). A 0.4.0 Reference-Completed release gives every
imputed cell a beta and an SE that match an effective sample size, `effective_n`, derived
from its `r2_pred` score (§15.1). A 0.3-series completion holds `imputed` and no score
(§15), and its imputed SE is unchanged: the scalar-N SE below, with `r = 1`.

**Reference N** is the Analysis's recorded `sample_size` (§7a, §8), whatever its
`sample_size_kind`: `total`, `case_control`, `effective` or `variant_level`, except for an
Analysis that keeps per-variant N (§8: a Ragged `n` plane, or a column of a Dense or
Hybrid Dense Component's `n` grid), whose reference N is the largest N it stores, over
every component of the release (#587). A completion reads it from the stored codes before
any block runs, refusing a code that is no sample size (a Hybrid's Overflow's in the one
windowed decode of its Overflow the completion makes anyway, whose reader refuses such a
code, never in a pass of its own, #593), and records each completed
Analysis's reference N as `completion_reference_n` (§7a), spelt as
`opengwasdb.model.analyses.spell_reference_n` spells it: the largest stored N, a whole
count without a decimal point, or, for an Analysis that keeps none, its `sample_size`, a
whole count likewise or, where it is fractional, its shortest round-tripping decimal as
Python's `repr` writes it (`10000.5`, and `1e-05` below 0.0001, the one place that writes
an exponent); never padding, a `.0`, a digit separator or an exponent the writer would not
write. A completion from
before this ruling recorded no `completion_reference_n`, and its reference N was each
Analysis's `sample_size`; the column's absence alone does not show that a release is one of
those (#579). Where a release records the column, a reader refuses an imputed row whose
value is blank or otherwise spelt. Where it records none, a reader takes `sample_size` only
where it is the reference N under either rule, and refuses an imputed row of an Analysis
that keeps per-variant N (§8, #597). A splice
that adds rows recording the column states it for the kept ones (§7a, #579). Completion refuses, naming the Analysis, to give fills to an Analysis whose
`sample_size` is blank or not positive. It refuses when it reaches the first LD block where
that Analysis has fills to fit (a missing row it owns, and the four observed tags the fit's
polynomial rescale needs, `impute.min_observed_points`), so
no release is written; an Analysis that receives no fills completes without one. The case-control scale cancels out of the SE,
because `s` below is measured on the Analysis's own SEs.

For an accepted fill at panel EAF `p`, with `h = 2p(1 − p)` and `r` its decoded code:

- **The fit is on the reference-N scale.** Each observed tag enters the LD-block fit as
  `z̃ = z × sqrt(reference_n / n)`, with `s̃e = se × sqrt(n / reference_n)`, weighted by
  `a = min(1, n / reference_n)` in the elastic net and in the score. The polynomial rescale
  after the elastic net is not weighted: the rest of the fit is the 0.3 fit, run on `z̃`.
  `n` is the tag's stored N where the release keeps one for the Analysis (§8): a Ragged
  `n` plane, or, for a `variant_level` Analysis of a Dense release or a Hybrid's Dense
  Component, its column of the `n` grid (§6a; #587). It is `reference_n` otherwise, so
  every other Analysis fits as it did before per-variant N was kept (`a = 1`, `z̃ = z`),
  and its fills are the same bit for bit. A completion logs, per Analysis and LD block,
  how many observed tags whose `n` holds the missing code it gave `reference_n` while
  preparing the fit: a count of substitutions, not of fits, since the kernel may still
  skip the block (fewer than four tags, the polynomial rescale's minimum). A Hybrid's
  Dense Component is fitted on its own tags only, as before: the Overflow's rows are off
  its panel.
- **The completed release keeps the N.** A completed Dense release, or Hybrid Dense
  Component, holds its source's `n` grid on the completed axis: each observed cell its
  source N, the missing code at every imputed cell and every row completion added (an
  imputed cell has no source N; its `effective_n` is its score's, §15.1), and at a source
  cell the completion did not carry (an SE above `float16`'s range). A Hybrid's rebuilt
  Overflow keeps each kept row's N in its `n` plane, and an Overflow row that crosses onto
  an extended panel takes its N into the Dense grid with its value.
- `s`, the Analysis's SE scale in the block, is the median, over the block's observed
  tags with a finite SE and 0 < p < 1, of `se × sqrt(h × n)`, with `n` as above. It is ADR
  0029's SE-scale median with each tag's N inside the root.
- `beta = z̃_imp × s / sqrt(h × reference_n)`, the imputed beta at the reference scale.
  It is not divided by the score.
- `SE = s / sqrt(h × reference_n × r)`.
- `Z = beta / SE`, and `effective_n = reference_n × r`.

The SE is computed from the decoded code, never the raw score, so the stored SE and the
`effective_n` a reader derives agree up to the SE codec's step (an `int8_residual` step is
0.5/127 in log space). Under a `float16` plan, as `build-ragged-besd` keeps beside its `n`
plane (§6a), its imputed SEs included, they agree to `float16`'s half-ulp, a relative
2⁻¹¹. Without an `n` plane the SE is the 0.3 series' scalar-N SE,
`s / sqrt(h × reference_n)` with every tag at `reference_n`, divided by `sqrt(r)`. An
imputed SE with r2 below about 0.37 becomes an exact SE exception under an
`int8_residual` plan (§6a): that costs bytes, not accuracy.

**The score is the panel's prediction, not rescaled.** It is the r2 of the target
predicted from the Analysis's observed tags in the panel, on the components the block's Z
fit keeps (its eigensystem at `thresh`, capped at `max_components` where one is set; #579),
with shrinkage `2 / sqrt(panel n)`. A score on more of the block's LD than the fit used
overstates the fit's accuracy: with the fit capped at 200 on the Pan-UKB EUR panel, fills the
95% basis the score had before scored 0.8–0.9 achieved 0.51 on UK Biobank and 0.29 on
FinnGen, and on the fit's own 200 components the score's calibration error is 0.012 and
0.037 (`docs/benchmark-output/opengwasdb_579_completion_calibration.html`). Shrinkage caps it at
`1 − 2 / sqrt(panel n)`: 0.928 on a 771-sample panel, which makes the SE of a perfectly
tagged target about 4–5% conservative, and near 1 on a panel of Pan-UKB's size.

`panel n` is the block's own sample count (it differs on X, Y and MT blocks), from the
record the panel's kind keeps. A CPRA-native panel's manifest (§13.3) records it as
`cpra_panel.json` → `blocks[<block id>].n`, taken from the manifest the panel's one gate
verified, never read again. A panel keyed on read records it beside each block, as
`n_individuals` in `<chr>/<block>.provenance.json` (771 throughout the HGDP+1kGP EUR
panel), read once, before any block runs, as a bound input of the panel (§12.1). A 0.4.0
completion refuses a block whose record gives no integer count of at least five, or whose
panel holds no record of it: it never assumes one. With `w` the fit's eigenvectors scaled
by the square roots of their eigenvalues, each row scaled down to unit variance where it
exceeds it and then by `sqrt(1 − 2 / sqrt(panel n))`, and `d` its row variance, a target
`t`'s score from tags `T` is `d_t − w_t' (I + Σ_T a w w' / (1 − a d))⁻¹ w_t`. A block's
Analyses with the same tags and weights share its factor. Fills are scored this way from CPRA
checkpoint format 7; a resume refuses a format-6 checkpoint, whose fills were scored on the
95% basis, so one release never holds both scores. A release scored this way records
`provenance.completion.r2_pred_basis: "fit_components"` (a Hybrid, on its Dense Component); a
0.4.0 completed release without
the key was scored on the 95% basis (nine were, on 9 December 2026), and a 0.3 completion
records none. A fill
whose code is 0, or whose Z or SE is not finite, is dropped: every fill a 0.4.0 completion
stores is scored.

**An observed MAF floor per Analysis, and no score threshold** (owner ruling, 7 December
2026, #565, amending ADR 0116 decision 4). An Analysis's **observed MAF floor** is the
smallest minor allele frequency, `min(f, 1 − f)`, over its observed associations with a
usable frequency (finite, in `[0, 1]`: the rule admission judges a frequency by), a Hybrid's
over both its components. A target whose panel MAF, `min(p, 1 − p)` with `p` at the
`float32` an imputed cell stores, is below the floor is skipped: it is not a fill and not a
failed attempt, and the Analysis's view at it is what it was before completion; a target at
the floor is kept. A Dense or Hybrid Dense Component keeps there the missing cell its source
held (`r2_pred` 255), as at a panel row completion never attempted; a failed attempt also
leaves a missing cell, but `n_missing` and `n_missing_imputation_failed` count it and never a
skip. A Ragged release holds no row at a skipped target, where a failed attempt holds a
missing row. Skips are counted per block apart from `n_missing` (§12). An Analysis
with no usable observed frequency has no floor, and none is assumed: completion refuses it,
naming it, at the first LD block where it has fills to fit, as it refuses a blank reference
N, and one that receives no fills completes, its floor blank. The evidence is #563's: on
the composite EUR panel, which carries Pan-UKB to an allele count of 50, 84.7% of
OGS-00027's (eQTLGen's) imputed cells sat at panel MAF below 1%, where eQTLGen publishes
nothing and held-out calibration cannot reach; the harness's nearest proxy, its 2,172
targets at panel MAF below 1%, covered 0.843 with a beta slope of 0.516. `validate` fails a
release holding an imputed cell below its Analysis's recorded floor, or one with imputed
cells and a blank floor (§20.0 `completion.below_floor`); an imputed cell that stores no
frequency, which no floor can judge (`completion.imputed_eaf`); and a Dense record counting
a skip as a failure (`completion.failed_total`). A 0.3 completion has no floor.

**The floor is recorded at build time** (owner ruling, 8 December 2026, #568). A 0.4.0
Observed-Only release's `analyses.tsv` carries each Analysis's floor, `observed_maf_floor`
(§7a), which its builder derived from the frequencies it stored, so a completion reads it
and makes no pass over the observed frequencies before its first block; that pass took
3,520 s on OGS-00009 (Dense, 2,514 Analyses × 9.8 M variants). A source built before #568
records none, and its completion makes the pass. Both are the one owner's result and give
the same floors, skips, records and arrays (tested per layout). A Hybrid's recorded floor
is already over both its components, so its completion reads neither the Dense
Component's frequencies nor the Overflow's. The completion trusts a recorded floor that
reads as a minor allele frequency, and refuses, by name, one that does not (a value outside
`[0, 0.5]`, or not a number), never reading it as no floor or deriving another in its
place. Whether the recorded floor is the stored frequencies' is `validate`'s to judge
(`analyses.observed_maf_floor`), not the completion's: checking it there would need the
pass the record saves, and `validate` already reads every frequency, so it judges the
record in its association scan at no extra read. **A wrong floor is caught on both sides of
the completion** (#568 fix round 1). On the source, `validate` fails a recorded floor that
is not its stored minimum. On the completed release, which records the floor it applied as
`completion_observed_maf_floor`, the same rule holds that to the smallest MAF of each
completed Analysis's observed associations in the release (imputed cells are not
observations): exactly, for every Analysis whose observations no splice coded again,
since every completion, a Hybrid's crossover included, carries them code for code
(#568 fix round 2). The exception is an Analysis a splice added, which the release records
in its `provenance.lineage` entries' `added` (§2b): its frequencies were coded once more
under SOURCE's plan, so each component's minimum may differ from its source's by that
component's plan's decode error, half an `int8_residual` step in logit units
(`EafEncoding.worst_case_relative_error`, none under `float32`), plus the decoded
frequency's own `float32` rounding, taken on the frequency, not its complement
(`exact_eaf_allowance`). So a completion that trusted a wrong recorded floor (Dense: 0.01
for 0.10000002384185791; Hybrid: 0.0999 for it) writes a release that fails `validate`, by
Analysis, which the registry pipeline runs before it publishes a release.

A user filters on `r2_pred` as on an
imputation INFO score. The score was calibrated against held-out observations (ADR 0116
has the method). Two tables follow. The first is the 6 December 2026 run that set the
score, on the 771-sample HGDP+1kGP EUR panel, before the reference-N fit and the observed
MAF floor. The second is the code that ships, on the production EUR panel. On eQTLGen,
6,002 masked targets in 24 Analyses, the share of `|beta_imp − beta_true| ≤ 1.96 × SE` was:

| r2_pred | share of targets | coverage at 1.96 SE |
|---|---|---|
| all | 100% | 0.945 |
| ≥ 0.8 | 86% | 0.968 |
| 0.6 to 0.8 | 13% | 0.823 |
| < 0.6 | 2% | 0.706 |

On a UKB Dense Store (16 Analyses, 8 case-control and 8 continuous, 28,499 targets) the
slope of true on imputed beta was 1.00 and coverage 0.999, case-control as continuous;
those blocks are mostly null. The eQTLGen table predates the reference-N fit, so its
betas are from a fit on raw Z; its SEs are the ones above. eQTLGen's tags are nearly
uniform in N. Where half of them were replaced by a 10% subsample of the same cohort, a
fit on raw Z made imputed betas about a third too large (slope of true on imputed beta
0.627, of imputed on true 1.346), and the weighted reference-N fit gave a slope of 0.998.

The production table is the same 24 eQTLGen Analyses and masking (seed 67), built with
`build-ragged-besd` and completed with `complete-ragged` at each Analysis's observed MAF
floor, with the reference-N fit, on the composite EUR panel
`panukb-hgdp1kgp-cpra-eur-ld-f22266a1`, every value read back from the stored release (#563's
harness, rerun for #565). Of the 8,140 held-out targets the code before the floor filled,
the floor skips 2,236, 2,172 of them at panel MAF below 1%; the rest are:

| r2_pred | targets | share of targets | coverage at 1.96 SE | slope of true on imputed beta |
|---|---:|---:|---:|---:|
| all | 5,904 | 100% | 0.961 | 0.985 |
| ≥ 0.8 | 5,131 | 87% | 0.975 | 0.973 |
| 0.6 to 0.8 | 519 | 9% | 0.898 | 1.008 |
| < 0.6 | 254 | 4% | 0.795 | 1.254 |

With half of each block's tags replaced by a 10% subsample of the same cohort, the same
production run filled 1,665 targets (the floor skipped 767), with coverage 0.948 and slope
0.998. The slope is through the origin. Above 1 at low score it means imputed betas there
are too small, not too large.

**Known limitation: LD mismatch.** The SE carries the panel's uncertainty about the
target, not the difference between the panel's LD and the cohort's. At low score the
error grows with |Z|: below r2 0.8, coverage is 0.87 at |Z| ≤ 2 and 0.36 at |Z| of 10 to
30. No SE derived from N can absorb it. Fills at r2 ≥ 0.8 cover 0.88–0.97 up to |Z| of
30. Treat a strong imputed signal at a low score as a pointer to a region, not a
measurement.

## 13. LD Reference Panel requirements

An LD Reference Panel used for Reference Completion MUST define:

| Requirement | Meaning |
|---|---|
| `reference_panel_id` | Stable panel identity |
| `reference_panel_version` | Panel version |
| `reference_assembly` | Genome assembly, matching the Store Release |
| `ancestry` | Population or ancestry label |
| variant list | Canonical ALIDs defining the Reference Variant Set (CPRAs for a 0.4.0 release, §4.0) |
| allele orientation | Orientation compatible with Store canonical ALID convention (from 0.4.0: REF:ALT, eigenvectors and EAF for ALT) |
| LD blocks | Block definitions used by the completion method |
| LD representation | Form in which LD is stored — see below |
| source cohort | Cohort the panel's LD was estimated from |
| sample size | Number of individuals contributing to the LD estimate |
| variant inclusion | Threshold governing which variants enter the panel |
| checksums | Integrity checks for reference files |
| provenance | Source, build, and filtering provenance for the panel |

If EAF is emitted for imputed associations, the LD Reference Panel MUST provide EAF for panel variants or declare why EAF is absent.

The Store Release reference assembly MUST match the LD Reference Panel reference assembly.

**X, Y and MT blocks** (ADR 0109). A panel MAY hold blocks under `ld_dir/{ancestry}/X/`, `Y/` and
`MT/`. Each block MUST lie in one ploidy zone (`opengwasdb.variants.ploidy`): GRCh38's PAR1
(X:10,001–2,781,479) and PAR2 (X:155,701,383–156,030,895) each in their own blocks, apart from
non-PAR X. A completion MUST refuse, when it reads it, a block whose extent crosses a PAR boundary,
or a Y block whose extent holds one of Y's PARs (Y:10,001–2,781,479, Y:56,887,903–57,217,415), whose
variants are on X, naming the block: the SE model scales by 2·EAF·(1 − EAF), a factor that cancels within a block only
when every variant in it carries one ploidy model. A PAR variant is on `X`, never under a PAR label.
A block's `EAF` on X, Y or MT is the frequency over allele copies — a male's non-PAR X counts once,
every Y and MT copy once — and its LD is computed with a male's one X copy coded 0/2. A Y block is
estimated from males alone.

**Completing a 0.4.0 release** (*introduced in 0.4.0*, ADR 0108 §7–§8): every panel
row's key is formed by `to_cpra` against the Byte Genome the release names (§2), its
`REF` column or indel-reference table as the declared reference, so a panel SNV whose
alleles do not include the genome's base names no CPRA and is not filled, and is
counted in `provenance.completion.panel_snvs_unplaced` as `allele_not_reference`. A row
is placed for ALT: its eigenvector row is negated and its frequency complemented where
its `EA` is the CPRA's REF. Completion unions CPRAs, so a panel indel spelt otherwise
than a source's is one variant, and is not imputed beside it (ADR 0108 §10). Which
sources a 0.4 package completes is §21.4's, and which Byte Genome it accepts §2's. A
CPRA-native panel (§13.3) is read as written instead, with none of this keying. The
rest of this section is the 0.3 series' rule.

A panel names its variants by an id whose two alleles are sorted, whatever the
genome's reference: every panel on the IEU host writes its 13.1 M indels that
way (issue #381). A panel indel is placed (§4) only by a reference the panel
declares (ADR 0079):
- a block's own `REF` column, where it has one; else
- the indel-reference table beside the panel's blocks,
  `ld_dir/{ancestry}/indel_reference.tsv.gz` (bgzipped, tabix-indexed; columns
  `chromosome`, `position`, `allele1`, `allele2` -- the id's alleles --,
  `reference`, `.` where unsettled, and `outcome`), with its provenance in
  `indel_reference.json`, whose `table_sha256` the table MUST match: a
  completion MUST refuse a table with no provenance or a different checksum.
  `scripts/build_panel_indel_reference.py` writes both from GRCh38 evidence,
  settling an indel only where a source reads it one way and none reads it
  otherwise, and never replaces either.

An indel neither settles names no ALID, is neither matched to a source's indel
nor filled, and stays in its block's LD; a fill there is dropped, and
`completion_quality` counts it neither imputed nor missing, since it counts only
rows the Store holds (the owner's ruling of 11 Nov 2026, ADR 0079's note). The
completion record counts it, in `provenance.completion.panel_indels`
(`unplaced.no_reference`). A
panel's eigenvectors and `EAF` are for each row's `EA`, and a Store's
statistics for its ALID's `A1`, so a row whose `A1` is not its `EA` -- a settled
panel deletion -- has its eigenvector row negated and its frequency complemented
before completion uses them. A row with no `EA` (an empty cell, or a block
with no `EA` column), or whose `EA` is neither of its alleles, names no ALID.
A completed release records how its panel placed its rows. In
`provenance.completion.panel_indels`: `reference_from` (`ref_column`, `table`,
`none`, `mixed`, or `cpra` for a CPRA-native panel, §13.3), each table read with its path, checksum, revision and
counts by outcome, the indels read and placed, and `unplaced`, the indels not
placed by reason (`no_reference`, `no_effect_allele`,
`effect_allele_not_an_allele`, `identity_invalid`), which sum to the
difference. In `provenance.completion.panel_snvs_unplaced`: the SNVs and
substitutions not placed, by the last three reasons. Every count is summed
over LD blocks: an indel on a block boundary counts once per block.

### 13.1 LD representation

A panel SHOULD store, per LD block, the **eigendecomposition** of the block's LD
matrix — all eigenvalues plus a retained set of eigenvectors — rather than the LD
matrix itself (ADR 0031). Reference completion consumes eigenvectors only, so the
matrix is not required to interpret or apply a panel.

The number of eigenvectors retained MUST be sufficient for the truncation the
Reference Completion Method requests, and the panel MUST record, per block, both
the retained count and the proportion of total eigenvalue mass it represents. A
fixed retained count is NOT sufficient: the number of components needed to reach a
given variance depends on the panel's sample size, so a count calibrated on one
cohort will silently under-resolve a panel built from a smaller one. Where a
consumer's requested truncation cannot be satisfied from the retained components,
it MUST surface that rather than proceeding with reduced variance.

Panels MAY additionally retain full LD matrices, but consumers MUST NOT require
them when a conforming eigendecomposition is present.

### 13.2 Panel power is not uniform across ancestries

Panels for different ancestries may be estimated from cohorts differing by orders
of magnitude in sample size, and a panel's LD matrix has rank at most one less
than its sample size regardless of how many variants it spans. Reference
completion quality therefore varies by panel construction independently of the
quality of the Analyses being completed. Because `sample size`, `source cohort`,
and `variant inclusion` are recorded per panel, that difference is discoverable;
comparisons of completion quality across ancestries MUST NOT assume panels are
equivalently powered.

### 13.3 CPRA-native panels

*Introduced with #535 (ADR 0114); `cpra_native` version `1.0.0`. Its names are
`opengwasdb.ld.format.cpra_panel`'s.* A CPRA-native panel is generated once from CPRA sources
(`opengwasdb ld panel`), keyed by CPRA and signed for ALT on their Byte Genome, and completes a
0.4.0 release only. It keeps §12.1's layout and adds a provenance file:

| File | Holds |
|---|---|
| `<ancestry>/cpra_panel.json` | `{"cpra_panel": {...}}`: `format` (`cpra_native`), `format_version`, `ancestry`, `sequence_digest` (a SHA-256), `sources` (each `kind`, `id`, `location` and `digest`, the SHA-256 of the source's provenance as canonical JSON, ADR 0106 §4; none empty; an LD Store that records its producer's frequency basis also `non_par_x_eaf_basis`, one `opengwasdb.ld.format.FREQUENCY_BASES` names, the basis its non-PAR X `EAF` is on), `rules` (`mac_min` 50, `mac_min_haploid` 10, `stored_variance` 0.99, `block_bounds` `inclusive`, `ld`, by each source's `kind`, how it gives a block's LD; `samples`; `regions`, each regions file the blocks were read from, its `path` and `sha256`), `blocks` (by `<chrom>/<start>-<end>`: `source`, an index into `sources`; `n_variants`; `n_dropped_mac`; `n`, the samples the chromosome is read from; `source_mac_floor`; `mac_floor`, the floor applied; `rank`; `components`; `variance`; `files`, the block's table and `.ldeig.npz` by their paths under `<ancestry>`, each its `size` and `sha256`; for a block from an LD Store, and only such a block, `quantisation`, required: its `scale`, `unstored_far_pairs`, the pairs past `near_bp` and within `far_bp` it holds no r for, and `unmeasured_beyond_far_bp`, the pairs past `far_bp`, each entered as 0, and the `negative_eigenvalues` set to 0, their `negative_mass` and its `negative_mass_share` of the trace, each count a whole number and the mass and share finite and non-negative), `empty_blocks`, `software` |
| `<ancestry>/<chrom>/<start>-<end>.tsv` | columns `cpra`, `position`, `alt_frequency`; one row per CPRA, in a 0.4.0 Variant Table's order (position, REF, ALT), each once |
| `<ancestry>/<chrom>/<start>-<end>.ldeig.npz` | `values`, every eigenvalue of the block's ALT-signed LD, descending; `vectors`, rows × retained components, holding at least `stored_variance` of the eigenvalue mass; `cpra_utf8`, `cpra_offsets`, `cpra_keys`, `cpra_order`, the rows' CPRA key sidecar in a 0.4.0 Store's layout (§4.0) |

A panel has no `EA`, no sorted id, no `REF` column and no indel-reference table. Every block
lies in one ploidy zone (§13), and each takes its LD from one source. `cpra_panel.json` is the
panel's manifest: every block, and each of its files' size and SHA-256, the lines of the panel's
digest (§12.1). A completion, Dense or Ragged, resolves the panel root once and passes it through
one gate before it reads any block, whether or not any Analysis reaches one. The gate is the only
place a panel's digest (§12.1) is computed, for a completion, a Hybrid Increment's preflight or
`opengwasdb ld-panel-digest` (`--byte-genome` for a native panel) alike:

- with no `cpra_panel.json`, the panel is keyed on read, and MUST be refused if any of its block
  tables is in this format (its header `cpra`, `position`, `alt_frequency`; a table naming
  `cpra` or `alt_frequency`, in any order, is one), before any file is hashed;
- it MUST refuse the panel when its `ancestry` is not the one asked for, and when its
  `sequence_digest` is not the completion's Byte Genome's, naming both, before any block file is
  read or hashed, and MUST refuse it to a 0.3 completion. It reads `cpra_panel.json` whole on
  every open and parses and hashes those same bytes, never a cached copy; the genome is compared
  once per join, here, and the inventory it returns carries the result;
- it MUST refuse the panel when its input files (§12.1) are not exactly the files
  `cpra_panel.json` records, or one's size or SHA-256 is not the one recorded, naming the first
  that differs; the digest it records is computed from the same hashes;
- it MUST refuse a block that is not the block `cpra_panel.json` declares, though its bytes hash
  as recorded: a table of `n_variants` rows; a key sidecar equal to the one those rows' keys
  encode to; `vectors` of `n_variants` × `components`; and `values` whose first `components`
  hold the recorded `variance` of their mass, at least `rules.stored_variance` (each block's
  `variance` and `rules.stored_variance` are required). The gate holds a block to this declared
  contract and no further: it does not re-derive the archive's content (an eigenpair order, say),
  as the panel's digest, which a 0.4.0 recipe pins, changes with any rewrite of the manifest;
- a block MUST be loaded only with the inventory the gate verified, its root resolved once and
  its ancestry the one asked for, whatever a linked directory is named, and MUST be refused when
  asked for as another ancestry's. The chromosomes and blocks read are those the verified
  `cpra_panel.json` declares, under the root the gate resolved, never the directory's at the
  time nor a root resolved again, and a
  declared file missing when it loads MUST be refused, never skipped; a block table in this
  format, known from its header or its panel's `cpra_panel.json` before it is parsed, MUST be
  refused, never skipped, to a reader that holds none. Each file a load opens MUST be hashed as
  it is read and refused unless its size and SHA-256 are the ones the verified manifest records,
  so a file replaced after the gate is never read. A completion refuses a block whose requested
  truncation needs more components than it stores (§13.1);
- a block whose eigenvectors cannot be read when it is completed is refused, never skipped;
- reads each row as written: its key is its CPRA, nothing is flipped or complemented, and every
  unplaced count in `provenance.completion.panel_indels` and `panel_snvs_unplaced` is 0, with
  `reference_from` `cpra`, though no block is read;
- a resumed completion MUST refuse a checkpoint that records no lineage of a CPRA-native panel,
  or another than the gate's;
- joins a Store variant to a panel row by CPRA, as it does any 0.4.0 panel's; one the panel does
  not hold is off the panel.

The generator reads a one-Store Genotype Store of format 0.3.0 or later (#538), and refuses an
older one, naming its format. It drops a row below the MAC floor of its zone, or below the
source's own floor where that is higher: 50 on the autosomes and X (a male's non-PAR X copy
counted once, its sex from every fileset's psam), 10 on Y and MT. A row's MAC is counted from its
decoded calls, as the build's own filter counts it, never from a rounded frequency: a dosage count
of 49.75 is below 50. It builds
the panel in a staged directory of its own, opens it there through the gate, as the ancestry it
is generated for, and publishes it whole only once the gate passes it; the digest it reports is
the gate's.
A block's LD is that of its standardised, PC-adjusted ALT dosages on its chromosome's samples,
its eigensystem taken from their singular value decomposition: no r is rounded, masked or set to
zero. It refuses a block that crosses a pseudoautosomal boundary.

*Added with #539 (ADR 0115).* A block MAY instead come from a CPRA LD Store (format 0.3.0;
`--ld-store`), its LD the eigendecomposition of the stored r among the block's rows. The
generator MUST refuse such a block when the store does not hold its chromosome and when a pair
within `near_bp` has no stored r. An unstored pair past `near_bp` enters as 0 (owner rulings, 2
Dec 2026), each kind counted in the block's `quantisation`: one within `far_bp` has a code below
`far_code_floor` (`unstored_far_pairs`, |r| < (floor − ½)/s); one past `far_bp` was never
measured (`unmeasured_beyond_far_bp`, no measured bound). An eigenvalue below the bound that
rounding to 1/s and that fill allow MUST be refused; a negative one within it is set to 0 and
recorded in `quantisation`: their count, their mass and its share of the trace (owner ruling, 3
Dec 2026: the clipping is accepted and recorded per block). The bound is necessary, not sufficient, and with unmeasured pairs
all but vacuous: it is accepted because the store's r was computed from genotypes. A row's MAC is
its stored ALT frequency over the copies the store's provenance records: 2n, n on Y and MT. On
non-PAR X it is 2·females + males from a store built from genotypes; from a store recording
Pan-UKB's frequency basis (`source.description`'s `frequency`, `dosage_mean_over_2n` over the
store's n, a male coded 0/2), the lower bound min(f, 1 − f)·n of the true MAC; a store that
records neither is refused there. That store's non-PAR X `EAF` is written as stored, on its
basis, which the source's record names (`non_par_x_eaf_basis`; owner ruling, 3 Dec 2026): it is
an allele-copy frequency wherever male and female frequencies agree (ADR 0115). A count within
one float32 step of its stored frequency, in copies, of a whole number is that number, and no
other count is moved. `rules.ld` MUST state an LD Store's method as done: the near refusal,
both fills and the clipping. A source MUST record the panel's ancestry. Before any block's LD is read, the generator
MUST check every block against every refusal its span, source and rows can meet (a ploidy
boundary, a chromosome the source lacks, a copy count, more rows at the MAC floor than LAPACK's
32-bit indices address) and name every block refused in one error, a composite's as a single
source's. A panel MAY take its blocks from several sources, each block from one: the generator
MUST refuse, before any block is read, sources that record different Byte Genomes (naming
both) or another ancestry, a source given twice, and two blocks overlapping past the endpoint
they share (the last for a composite only). With `--genotypes` and `--ld-store` both, the autosomes and
non-PAR X come from the LD Store and PAR1, PAR2, Y and MT from the Genotype Store (#526's EUR
composite). `--jobs` generates blocks in that many worker processes; the panel is the same as
one generated in one process at the same `--threads`. The gate reads such a panel as any other:
its manifest lists every source and each block's.

*Added with #516 (ADR 0120).* Finished panels MAY be joined into one (`opengwasdb ld panel-join`),
each giving the chromosomes named, or all it holds. The join MUST keep each block's files byte for
byte, MUST refuse a chromosome that two panels give and one that a panel asked for it lacks, and
MUST refuse panels of different ancestries, Byte Genomes, MAC floors, stored variance or LD method
for one kind of source. It MUST publish the joined panel only once the gate has opened it.
`rules.joined_from` records each input's path, its manifest's SHA-256 and its chromosomes.

*Added with #516 (ADR 0121).* An autosomal block MAY instead come from Pan-UKB's published
covariance matrix (`opengwasdb ld panukb-panel`; source kind `panukb_matrix`), its r the covariance
over the root of its two variances, not rounded and with no pair filled, so it records no
`quantisation`. The generator MUST refuse a block holding a pair the release did not measure, which
it stores as 0 or not at all. A row past the release's 10 Mb band of the rest of its block MUST be
dropped. A row's MAC is min(f, 1 − f)·2n of its published ALT frequency. A panel's
ancestry is the one Stores name: SAS is read from Pan-UKB's CSA group, which the source's `id` names.

## 14. Reference completion method requirements

The Reference Completion Method MUST record:

| Field | Meaning |
|---|---|
| `method_name` | Algorithm name |
| `method_version` | Method version |
| `software` | Software/package and version |
| `parameters` | Parameters affecting imputed Z or SE |
| `required_reference_inputs` | LD reference files/data required |
| `deterministic` | Whether same inputs produce same output |
| `quality_metric` | Definition of recorded quality values |
| `quality_thresholds` | Pass/fail or reporting thresholds, if used |

The initial intended method family is LD-eigenvector based imputation of Z and SE. The store format is not locked to one algorithm: different methods are valid if they record provenance, satisfy the `z + se` output contract, and pass validation.

The initial Reference Completion implementation should use the existing `pleiodb` imputation work as prior art:

- method source: `https://github.com/explodecomputer/pleiodb/blob/main/src/pleiodb/impute.py`;
- benchmark and reference-file location notes: `https://github.com/explodecomputer/pleiodb/blob/main/scratch/imputation_benchmark.qmd`;
- benchmarked LD panel root recorded there: `/local-scratch/projects/genotype-phenotype-map/data/ld_reference_panel_hg38/EUR`.

That prior art uses LD block TSV files alongside `.unphased.vcor1.gz` LD matrices, treating the eigendecomposition as a derived cache. Under §13.1 that relationship is inverted: the eigendecomposition is the primary panel artifact and the LD matrix is optional. Panels produced before that decision may still carry matrices, and a conforming reader MAY use one to derive a missing decomposition, but MUST NOT require it when a decomposition is present. These file types remain implementation inputs to the Reference Completion Method and MUST be captured through LD Reference Panel and Reference Completion Method provenance when used.

## 15. Association Status encoding

Reference-Completed Stores encode Association Status using a per-plane **missing marker** plus an imputed mask; from format 0.4.0 the `r2_pred` score takes the mask's place (§15.1).

Each statistic plane's missing marker is defined by that plane's declared encoding, not by its dtype: a floating-point plane marks a missing cell with NaN, and an integer plane with the reserved sentinel its codec declares. Every release declares an encoding (§6a), so there is no plane whose marker has to be inferred. Stating it in terms of the codec rather than of NaN is what lets an integer `z` plane, which cannot hold NaN, express the same contract (ADR 0037, ADR 0038 §6).

A cell is **present** exactly when neither its Z nor its SE carries its plane's missing marker. Finiteness plays no part: **an infinite value is a value.** A release before format 0.2.3 may hold an SE above a `float16` plane's range as `+inf` beside a finite Z, and that cell is present, `observed` or `imputed` by its mask, in every reader of every layout (ADR 0070).

**An SE above 65,504 is not stored** (issue #338, ADR 0068). 65,504 is the largest value a `float16` plane holds; an SE above it -- `+inf` included -- is not a value this format stores: the SE is judged as stored (§7), after any SD standardisation (ADR 0084), so a source SE can pass or fail by its Analysis's `original_sd`. From format 0.2.3 a writer MUST NOT store such an association under any plan: a grid holds the cell missing, in Z and SE together (and so with no frequency and no imputed flag), a sequence holds no row for it, and `analyses.tsv` counts it per Analysis (`n_missing_se_out_of_range`, §7a). Whether an association is kept never depends on the plan: an `int8_residual` plane could hold such an SE as an exact exception, and does not. Nor does a kept SE decode above 65,504 under any plan: a residual code whose decoded value would read above it is an exact exception, held as its value (§6a). The rule is the writers' one gate (`storable`, ADR 0077), applied before an encoding is measured, and an SE encoder refuses such an SE rather than write it. A Reference Completion applies it to the cells it carries from its source and to its fills alike (§12). A release at 0.2.3 or later holding an SE above 65,504 is invalid (`associations.se_out_of_range`, §20); one before 0.2.3 holding `+inf` is reported (`associations.se_infinite`), as it is a value there.

State derivation:

| Z | SE | imputed mask | Association Status |
|---|---|---|---|
| present | present | false | observed |
| present | present | true | imputed |
| missing | missing | false | missing |

Invalid states:

- only one of Z or SE is missing — the two markers MUST agree;
- imputed mask is true while Z or SE is missing;
- a marker payload is non-canonical (for a float plane, a non-canonical NaN).

Builders and validators MUST reject invalid states. A builder rejects them through Association Admission (ADR 0072): a source row becomes a cell only through an Analysis's gate, which admits a row only with both a usable Z and a usable SE, and a writer handed cells from anywhere else checks them with `require_admitted`. Readers MUST refuse them: a query whose region holds an invalid cell fails, naming the component and the cell, rather than dropping it or reading it as missing (ADR 0070).

The imputed mask is:

- dense boolean or uint8 Zarr for Dense Reference-Completed grids;
- association-aligned boolean or uint8 Zarr for Ragged Reference-Completed sequences;
- chunk-aligned with Z and SE arrays.

The imputed mask is not a sparse offsets index like the top-hit significance index.

### 15.1 The r2_pred score (0.4.0 Reference-Completed)

*Introduced in 0.4.0* (epic #556, ADR 0116). A Reference-Completed 0.4.0 component holds
no `imputed` mask. It holds `r2_pred` instead: a `uint8` array holding, for each imputed
cell, the coded predicted r2 of its fill, and `255` for every other cell. A 0.3-series
release keeps `imputed` as above, and its readers and writers are unchanged.

| Item | Value |
|---|---|
| Array | `r2_pred`, `uint8`, fill value `255` |
| Code | `code = clip(round(r2 × 254), 0, 254)`, rounding half to even; a score that is not finite has no code and is never encoded |
| Decode | `code / 254`, from 0 to 1 in steps of 1/254; `255` (no score) decodes to NaN and is never divided |
| Where | wherever a 0.3-series Reference-Completed component holds `imputed`, with the same shape, chunks, shard and alignment: the Dense grid, the `ragged/` association rows, the Ragged By-Variant Index copy (`ragged/by_variant/`), each `top_hits/<tier>/` and each Indexed Variant Subset |

Every place this specification names a Reference-Completed component's `imputed` mask
reads, for a 0.4.0 component, as `r2_pred`, judged by the rule below: the chunk table
(§10a), the Indexed Variant Subset arrays (§10b), the By-Variant Index (§11.1), the
Top-Hit tiers (§18) and the completion totals (§12), where "the cells the imputed mask
marks" are the cells whose code is not `255`.

**A Hybrid's Ragged Overflow is the exception: it holds no `r2_pred`**, nor `imputed`
(ADR 0026). Reference Completion targets only the Dense Component, so every Overflow
association is observed and has no score; a reader treats it as code `255`. A panel crossover
folded from the Overflow into the Dense Component is an observation too: its cell holds code
`255`, replacing any fill that was there. A Hybrid's Dense Component stores `r2_pred` as a
Dense release does.

The presence rule above is unchanged, and the score takes the mask's place in the
state derivation:

| Z | SE | `r2_pred` | Association Status |
|---|---|---|---|
| present | present | `255` | observed |
| present | present | 1 to 254 | imputed |
| missing | missing | `255` | missing |

Invalid states, beside those above:

- a code other than `255` where Z or SE is missing;
- a code of `0`: a fill whose score codes to 0 carries no information, and completion
  drops it, leaving the cell missing;
- on a Ragged component, an imputed row whose `n` is not the `n` plane's missing
  marker. An observed row keeps its source `n` exactly; an imputed row holds none.

An observed cell carries no score. A Hybrid crossover (§12) is an observed cell, so the
value it folds into the Dense Component carries `255`. A Store holds no score for a
missing cell either, so a cell whose fill was dropped (code 0, an SE above 65,504, or
two blocks' fills disagreeing) is missing with code `255`.

**A 0.4.0 Reference-Completed component that carries `imputed`, or that carries no
`r2_pred`, is refused on opening**, naming the component (ruling 6 of epic #556). No such
release was published: when the score was introduced, every 0.4.0 Store under
`/data/opengwasdb/stores-0.4.0` was Observed-Only (checked 6 December 2026), so no 0.4.0
release has to be read both ways. An Observed-Only 0.4.0 component holds neither array.

A reader decodes the score in one place and derives `r2_pred` and `effective_n` only
for the rows it returns (§19). The precision an imputed cell's Z and SE carry, and what
the score means for it, are §12.2's.

## 16. Dense Reference-Completed layout and overflow

A Hybrid Store Release physically nests its Dense Component as a Dense Store
Release at `<store>/dense` (§1), opened the same way as a standalone Dense
release, with `dense_to_shared.npy` mapping each Dense Component row to its
index in the Hybrid release's shared variant table. Its Ragged Overflow
Component lives in the Hybrid release's own `data.zarr/ragged`, alongside the
shared `variants.tsv.gz` and its sidecars covering both components (§4).

**From format 0.3.0 the Dense Component shares the Hybrid release's variants and
Analyses** (#472, ADR 0102 §4). Its envelope is `manifest.json`, `data.zarr/`,
`dense_to_shared.npy` and, when Reference-Completed, `index.sqlite` holding its
`completion_quality`. Its rows are the panel's, `0..n_panel-1`, the rows of its
grid, and:

- `dense_to_shared.npy` is `int32`, one entry per grid row, strictly ascending, each
  a row of the shared table. It is the component's whole variant identity: a reader
  names a Dense row's variant by the shared row the map gives, and a shared row's
  Dense row by a binary search of the map (a shared row it does not hold is off the
  panel);
- an identifier or a range is resolved once, against the shared sidecars, and its
  Dense rows reached through the map, so there is no second index to disagree with
  the first (#481, where a completed release's Dense copy had lost rsIDs and every
  `source_alid` the shared table kept);
- the Analyses are the root `analyses.tsv`'s. It counts each Analysis's Top-Hit
  Counts and `n_missing_se_out_of_range` over both components. Before 0.3.0 the
  Dense Component's own copy counted only its own, so it undercounted the first
  (issue #107); no reader needs its own count of the second, since a completion of a
  0.3.0 Hybrid carries the root's count into the completed root, which then counts
  what a completion of the 0.2.3 form counts.

A 0.2 Hybrid's Dense Component carries the full Dense envelope (§1) as well, a
copy of the shared table's rows and of the Analyses.

For Dense Reference-Completed releases:

- the dense matrix axis MUST contain only Reference Variant Set variants;
- observed off-panel associations MUST be stored in Ragged Overflow rather than discarded;
- Hybrid source-coordinate routing MUST treat allele-letter case as insignificant when
  matching a variant reference, without changing source effect-allele order or
  association sign/frequency orientation; conflicting case-folded source keys
  MUST fail rather than select a Dense target arbitrarily;
- the dense axis SHOULD be identical across Stores completed with the same LD Reference Panel.

Observed-Only Dense releases remain source-faithful and do not require an LD Reference Panel or panel-defined axis. A later Reference-Completed release MAY use a different dense axis defined by the LD Reference Panel.

Queries against Dense Reference-Completed releases with Ragged Overflow include overflow results by default for exact and range queries. Returned rows MUST expose Query Component when multiple components are involved.

## 17. Ragged Reference-Completed regions

For Ragged Cis-and-Signals molecular Stores, Reference Completion is bounded to retained regions:

- complete cis regions within existing cis boundaries;
- complete significant trans regions within existing trans-region boundaries;
- do not expand singleton suggestive associations, nor any other row kept for a
  reason other than a signal.

An Analysis's **regions** are its cis region, where it has a Trait position, and
its significant trans regions, each completed only within its own boundary: an
inclusive `[start, end]` on one chromosome, in the Store's assembly (GRCh38).
Their boundaries are the ones the Store's build recorded, in its **region table**,
`regions.tsv` (§1; ADR 0039 as amended, issue #430). It is the table a Release
Bundle's prep filter writes as `sidecars/sparse_regions.tsv`: a header row and
one row per region the build kept rows for, read by its `analysis_id`,
`region_id`, `region_kind`, `chromosome`, `start`, `end` and
`source_genome_build` columns; any other column is carried and not read.
`build-ragged-ssf --regions TABLE` refuses a table that breaks any rule below,
before building, and writes it into the Store with every row it holds, declaring it in the
manifest's `regions` entry by path and SHA-256 (§2). Reference Completion and the
Observed-View Check find it through that entry in the Observed-Only source, never
by the file alone, and refuse a source whose `regions.tsv` the manifest does not
declare, whose declared file is missing, or whose bytes are not the declared
SHA-256; the completed release carries the file unchanged, byte for byte, and the
entry with it. `validate` checks it when present or declared (§20). A Ragged
release whose Association Coverage is not `cis` and that declares no
`regions.tsv` MUST NOT be completed: it may hold significant regions
only the table records, which completing without it would leave out, so it is
refused and must be rebuilt with the table. A `cis` release without one is
completed on its Trait positions.

- `region_kind` is one of `cis`, `significant_trans`, `suggestive_trans` and
  `qc_panel`, and **only `cis` and `significant_trans` rows are completion
  regions**;
- the cis region's boundary is the table's `cis` row for the Analysis where it
  has one, and otherwise its Trait position plus or minus `cis_window_bp`
  (`complete-ragged --cis-window-bp`, recorded as
  `provenance.completion.cis_window_bp`);
- each significant trans region's boundary is a `significant_trans` row;
- `suggestive_trans` and `qc_panel` rows never make a region, however many of
  them fall in one LD block: they stay observed associations, and a QC panel's
  rows across the genome complete nothing;
- a row of any other kind, a row in another assembly than the release's, a row
  whose `start` is not between 1 and its `end`, a table missing a column above,
  and a row naming an Analysis the release does not hold are refused.

Not every Store Family has a Trait position: a family with no single encoding
gene per Analysis (small-molecule metabolomics, say) carries no
`trait_chr`/`trait_bp` at all, by design. Such an Analysis's regions come from
`regions.tsv` alone, so completing one the table says nothing of MUST be refused,
never completed by another rule; one the table gives no significant region is
carried Observed-Only.

An LD block is completed for an Analysis when its extent overlaps one of the
Analysis's regions. A region no block overlaps, in a gap of the panel or on a
chromosome it lacks, is completed nowhere; that is not refused, and the
completion names it by `region_id` in its summary (`regions_without_block`). The fit uses the Analysis's observations at all of that
block's panel variants, inside the regions or not, as `completion.block.run_block`
fits; only the panel variants inside a region's boundary become imputed or
missing rows, and observed rows outside every region stay exactly as the source
holds them. A block that holds only suggestive or QC-panel rows of an Analysis
gains it no row. Before issue #430, an Analysis with no Trait position was
completed in every block holding `impute.min_observed_points()` of its
observations, whole, and one with a Trait position in every block touching its
cis window, whole; both rules are withdrawn.

Each completed region contains:

- the full slice of Reference Variant Set variants within the region boundary, but for a 0.4.0 completion's targets rarer in the panel than the Analysis's observed MAF floor (§12.2), at which it holds no row;
- observed off-panel variants inside the same boundary;
- missing-marked statistic rows (§6a, §15) for reference-panel variants that were neither observed nor imputed, a target skipped below the floor excepted.

Observed, imputed, and missing rows belong to the same ragged association sequence. Ragged Reference-Completed stores do not create a separate imputed-ragged component.

Observed off-panel variants inside a Ragged Reference-Completed region have ordinary observed Association Status and are not labelled as a separate Query Component.

## 18. Top-hit query contract

Top-Hit Queries return the associations whose two-sided p clears a threshold (|z| at least `z_critical(threshold)`), in `(analysis_index, variant_index)` order: the order a tier is stored in, not an order of significance. `limit` keeps the first rows of that order, after `observed_only`.

**What a threshold selects** (ogquery 0.15, opengwas/ogquery#59; opengwasdb#584). A `threshold` need not be a stored tier. A Dense or Hybrid release answers it from the tightest stored tier at or above it (a tier's threshold is its p-value ceiling, so `1e-7` reads the `5e-6` tier) and cuts that tier's rows at `z_critical(threshold)`, so the answer is every association that clears the threshold asked, never the tier's whole. Only a threshold looser than every tier the release stores is refused (`UnstoredThresholdError`). Under ogquery 0.13, which opengwasdb pinned until #584, a threshold within rounding of a stored tier (`4.6e-8` or `5.4e-8` against `5e-8`) read that tier whole, uncut, and any other threshold that was not a stored tier was refused.

Dense, Ragged, Ragged Overflow, observed, and imputed associations have equal priority: the answer does not depend on storage component or Association Status.

Both Dense and Ragged components SHOULD provide Top-Hit Indexes using the same thresholds and result contract. The physical index encoding MAY differ by layout.

Each threshold tier stores `variant_index`, `analysis_index`, `z` and `se` in
`(analysis_index, variant_index)` order, and `analysis_offsets` addressing one
Analysis's slice; an index that predates `analysis_offsets` is still read (below). A 0.2
tier also stores `abs_z` (|z|, `float32`) and `p_value` (`erfc(|z| / sqrt 2)`,
`float64`); nothing but the validator read them, and it recomputes both from `z`,
so a 0.3.0 tier MUST NOT carry them (ADR 0102, #471). Every row's |z| clears the
tier's threshold: it is at least `z_critical(threshold)`. When the component can
report effect allele frequencies, the tier SHOULD also store decoded `eaf` as
`float32` in that identical order. Readers MUST use it when present and MUST
fall back to the component frequency plane when reading an older index. An
index without `eaf` therefore remains compatible; rebuilding the derived index
adds the fast path without changing the Store's association data or format
version.

Default thresholds:

```text
5e-8
5e-6
5e-4
```

Top-hit results from Reference-Completed releases include imputed associations by default. Observed-Only Query mode applies to Top-Hit Queries as well as exact and range queries.

**What each layout answers, and when** (#483, the owner, 24 Nov 2026). A Top-Hit Index is an accelerator; the answer at a stored tier is the same on every layout, and the layouts differ only in what they do for a threshold with no stored tier.

- **Dense** answers from its stored tiers only and MUST NOT scan the grid: a scan reads every cell of an Analysis and takes hours on a release of OGS-00016's size. A `threshold` is read from the tightest stored tier at or above it and cut at `z_critical(threshold)` (above). A `threshold` looser than every stored tier MUST raise an error naming the threshold and the stored tiers (`UnstoredThresholdError`); it MUST NOT return an empty answer.
- **Hybrid** answers from its Dense Component's stored tiers only, because that component cannot scan; a threshold looser than every one raises the same error, so the Overflow never gives part of an answer. Its Dense Component and its Overflow each pick their own tightest stored tier at or above the threshold (at `1e-7`, the `5e-6` tier of one and perhaps the `5e-4` tier of the other, each cut at `z_critical(1e-7)`), and the Overflow scans only when none of its tiers is that loose, and `limit` applies to each component and then to the merge.
- **Ragged** answers from its tightest stored tier at or above the threshold, cut at it, and scans only when no tier is that loose: it scans the CSR a window at a time, never a whole Analysis at once, against the same `z_critical` the index is built with, so a scan and a stored tier agree at the boundary.
- A stored tier **without `analysis_offsets`** answers one Analysis on every layout from that tier: a reader filters the tier's rows by `analysis_index`, and a Dense reader never scans the grid.
- An `analysis_id` the release does not hold MUST raise an error naming it (`UnknownAnalysisError`) on every layout; an empty answer is indistinguishable from "no association". Every other query that names an Analysis raises it too (§19).

### 18.1 Clumps of the 5e-8 tier (optional)

The **Clumps** of a Store Release are its 5e-8 tier clumped at build time, each Analysis
against its Assigned Ancestry's LD Store, by `opengwasdb.ld` (ADR 0106, issue #417). They are
one thing in two places: what `LDStore.clump` returns for an Analysis, an
`ogquery.ld.query.results.Clumps` (`ogquery.ld.query.results`), is what this
component persists, its `lead` as an offset and its `r` as a code, one row per tier row. They
are optional, derived and rebuildable: deleting them, with their manifest entry (§2) and
their two `analyses.tsv` columns (§7a), changes no other answer the release gives, and
they do not move `format_version` (§21.1). Only the 5e-8 tier is stored, in one Clumping
Configuration; any other tier or configuration is clumped when it is queried (#419). They are
a component of format 0.3.0 and of no earlier format, and they do not move it (§21.1, ADR 0106
§9). Under ADR 0102's rule they are *read*, an accelerator that also needs an LD Store outside
the release (§1.1, ADR 0106 §11), and they ship once a query reads them (#419). This section
says what the stored data mean; the Store Reader reads them (`TopHitTier.clumps`, *Reading*
below), and #419's Top-Hit Query is the first query to.

**Where.** In the 5e-8 tier's group, `p_5e_08` (`threshold_key(5e-8)`,
`ogquery/top_hits.py`), of every component holding one:

```text
data.zarr/top_hits/p_5e_08/
  analysis_offsets, variant_index, …   the tier (§18)
  clumps/
    default/                           the one Clumping Configuration; attribute "clumps" (below)
      lead                             int32, one entry per tier row
      r                                int16, one entry per tier row
```

`default` is the only configuration a release may hold: another name under `clumps/`, or a
`clumps/` group without `default/`, is invalid. A Hybrid release holds the group in each
component with a 5e-8 tier, `<root>/data.zarr/…` for its Ragged Overflow and
`<root>/dense/data.zarr/…` for its Dense Component. Both arrays have the tier arrays' role and
chunking (`ArrayRole.TOP_HIT_INDEX`, `TOP_HIT_CHUNK_SIZE`), so one Analysis's entries are read
from the tier's own `analysis_offsets`. The tier writer replaces the whole tier group
(`write_index`), so a rewritten tier never keeps the Clumps of an earlier one. A release of a
format before 0.3.0 carries none.

**The clump slice.** An Analysis's clump slice is its rows of the 5e-8 tier in tier order; in a
Hybrid release, its Dense Component rows followed by its Ragged Overflow rows. An offset is a
position in that slice, from 0, so a Dense Component row may name a lead past its own rows.

**What is clumped, and how.** An Analysis is clumped as its `assigned_ancestry`, or, where that
is blank (Unassigned), as the attribute's `unassigned_as` when that is not null. It is clumped
when the ancestry it is clumped as is an entry of the attribute's `ld_stores`; every other
Analysis is not clumped. The step that writes the component takes the Assigned Ancestry → LD
Store mapping, and the ancestry Unassigned Analyses are clumped as (`opengwasdb clump
--unassigned-ancestry`), as explicit inputs and has no default of its own (ADR 0106 §2, as
amended 7 Dec 2026). `analyses.tsv` keeps the blank. For a clumped Analysis, every observed row
of its clump slice is given to `LDStore.clump` (`ogquery.ld.query.ldstore`, ld-store §9) against
its ancestry's LD Store, at r2 equal to that store's recorded `t_far` and kb 8,000 (W =
8,000,000 bp): a row joins a lead at r̂² > r2 and d < W, plink2's edges. A release clumped before
opengwas/opengwasdb#566 records kb 10,000 (W = 10,000,000 bp); it is judged, and re-clumped, at
the window it records.

- **Y Store.** The mapping may also give an ancestry a Y Store (`opengwasdb clump --ld-store-y
  ANCESTRY=PATH`; ADR 0109 decisions 5 and 14): a males-only LD Store **or Genotype Store**
  holding chromosome Y alone, since a store has one sample axis and one n (HGDP+1kGP's Y Stores
  are Genotype Stores). `ld_stores_y` records its `kind`. Its Analyses' chromosome Y rows are given to the Y Store,
  at r2 equal to its `t_far`, and every other row to the ancestry's LD Store; a clump never
  crosses a chromosome, so the two never meet. The step refuses a Y Store for an ancestry it maps
  no LD Store to, and one whose `variant_filters.ploidy` does not record chromosomes `["Y"]` and
  no female (ld-store §7), unless it is a Genotype Store of format 0.3.0 holding Y under its own
  sample mask: that Store, which may hold other chromosomes, is read through its Y mask, with
  Y's n and t_far, as the next bullet but one reads an ancestry's own Store (stores#601: EUR's
  HGDP+1kGP Store beside Pan-UKB). A Y Store coding r at another `r_scale` than its ancestry's
  LD Store has its rows' r coded at the LD Store's, rounded away from zero, so an Analysis's r
  codes keep one scale (*`r`*, below) and a member's coded r² never falls under the r2 it was
  clumped at; its `ld_stores_y` entry records that `r_scale`. Without a Y Store, Y rows are
  absent from the LD Store, which holds no Y, and are marked −1.

- **MT Store.** The mapping may also give an ancestry an MT Store (`opengwasdb clump
  --ld-store-mt ANCESTRY=PATH`; ADR 0109 decision 5): an LD Store or Genotype Store holding
  chromosome MT alone, built from MT's own keep (the ancestry's unrelated keep less the samples
  with no chrM call), of either sex. `ld_stores_mt` records it. Its Analyses' MT rows are routed
  to it as Y rows are to a Y Store, refused as a Y Store is, but for sex (for an ancestry with
  no LD Store, and when its `variant_filters.ploidy` does not record chromosomes `["MT"]`,
  unless it is a Genotype Store of 0.3.0 holding MT under its own mask), and its r is coded at
  its ancestry's LD Store's `r_scale` as a Y Store's is.

- **One Genotype Store holding Y and MT (#538, ADR 0113).** A Genotype Store of format 0.3.0
  reads each chromosome from its own sample mask, with its own n and t_far (genotype-store spec,
  *Sample masks*), so an ancestry's one Store, given as its LD Store, is also its Y Store and its
  MT Store for each of those chromosomes it holds: its Y and MT rows go to it at r2 equal to that
  chromosome's `t_far`, and `ld_stores_y` and `ld_stores_mt` record it, the entry's `n`,
  `samples_sha256`, `t_far` and `r2` the chromosome's (its mask's), every other key the Store's.
  A Y mask recording any female, or unknown sexes, is refused. Re-clumping needs only
  `--ld-store`. `--ld-store-y` and `--ld-store-mt` give a store of Y or MT alone beside an LD
  Store that does not hold that chromosome: an LD Store, a Genotype Store before 0.3.0, or a 0.3.0
  Genotype Store of that chromosome alone, as EUR's Y and MT come from HGDP+1kGP beside Pan-UKB's
  LD Store (ADR 0113, decision 7). For an ancestry whose LD Store holds the chromosome under its
  own mask, the flag naming another store is refused, naming both, and naming the same path is
  that Store (as a splice re-gives a recorded store).

- **A Y or MT row goes to that chromosome's store alone.** Without one, it is marked −1 and is
  never given to the ancestry's LD Store, so a group records a clumped Y or MT row only beside
  the store that clumped it (`clumps.greedy`). An LD Store whose `variant_filters.ploidy`
  records Y or MT is refused as `--ld-store` (a Genotype Store of 0.3.0 apart, above), naming
  it, the chromosome and `--ld-store-y` or `--ld-store-mt`: given as the LD Store, its Y or MT rows would all be marked −1, where 0.29.0
  clumped them against it. No result changes for this: no LD Store holds Y or MT: all six under `/data/opengwasdb/ld-stores/` (the five HGDP+1kGP v2 Genotype Stores and panukb-EUR-k15) record `autosomes_only` true and hold chromosomes 1–22 alone (verified 29 November 2026).

- **Order.** |z| descending, ties by Store Variant Index ascending; never raw p, which
  underflows to 0 past |z| ≈ 38. A 0.3.0 tier stores `z` and no `abs_z` (§18), so |z| is taken
  from `z` through `top_hits.recomputed_abs_z_and_p` (`opengwasdb/top_hits.py`), the |z|
  `top_hits.threshold` recomputes. `clump` leads with the largest score and breaks
  ties by the LD Store's row order (`_component`, `ogquery.ld.query.clumping`), which
  differs from the Store's at a translated indel. So the step passes a score that is larger for
  a stronger row and has no ties: **n − rank**, where n is the rows given and rank 0 is the
  largest |z|, ties by Store Variant Index ascending. The score enters only that ordering, so
  for distinct |z| the leads are those of plink2's greedy on |z|. A score of the rank itself
  would lead with the weakest row.
- **Hybrid.** The Dense Component's tier `variant_index` is a panel row of its grid, and the
  Ragged Overflow's a row of the shared Variant Axis. The Dense Component carries no Variant
  Axis of its own (§16, #472), and the Store Reader resolves its rows through the shared axis
  and `dense_to_shared.npy` (`PanelVariantAxis`, `ogquery/panel_axis.py`). Order
  and identity use the shared index, so a Dense Component row is mapped through
  `dense_to_shared.npy` (`dense_to_shared_path`, `ogquery/hybrid.py`) first.
  "Store Variant Index" below always means the shared one.
- **Identity.** A row's ALID is its shared Variant Axis ALID, read from the ALID sidecar (§4;
  `VariantAxis.identity_by_indices`, `ogquery/variant_axis.py`). A 0.3.0
  release spells an indel's ALID reference first (ADR 0079, ADR 0105), and LD Stores spell
  indels sorted, so it is translated to its sorted spelling through `opengwasdb.variants`
  (`normalise.sorted_alid_alleles`) before the lookup, and the sign of r flips for each of the
  row and its lead whose A1 the translation swaps. *On a 0.4.0 release* (ADR 0108 §9),
  a row is looked up by its CPRA, untranslated, in an LD Store whose `cpra_normal_form`
  equals the release's (`require_ld_joinable`; LD Store format 0.3.0, ADR 0111), and r is signed for
  ALT on both sides, so no sign flips; an LD Store of another form fails the step, naming
  both forms. No 0.4.0 row is ambiguous (below), since an insertion and the deletion of
  one sequence are two CPRAs on both sides.
- **Ambiguous identity.** An insertion and a deletion of one sequence at one position share a
  sorted spelling (`T:TA` is both `T>TA` and `TA>T`). A row whose variant's sorted spelling is
  also another shared Variant Axis variant's is ambiguous: it
  is never looked up, and is marked −3. What a sorted LD Store holds under a shared spelling it
  holds for one of the two, and it does not record which (`resolve_sorted_reversed_indels`), so
  every indel looked up by such a spelling is counted in its entry's
  `indel_rows_by_sorted_spelling` (ADR 0106 §6; #462 removes the exposure).
- **Refusals.** An LD Store that refuses the configuration (ld-store §9: a recorded `far_bp`
  under 8,000,000, say), or whose `reference_assembly` is not the release's, fails the step,
  naming the store; its Analyses are never silently left unclumped. So does an ancestry to clump
  Unassigned Analyses as that is blank or that the mapping gives no LD Store. So does a release of any
  format but 0.3.0, 0.3.1 and 0.4.0, named by its `format_version`; a 0.3.1 Store or Dense
  Component whose stamp disagrees with its features (§21.3); one with no 5e-8 tier; and a
  Reference-Completed one whose 5e-8 tier has no `imputed` array (0.3 series) or no `r2_pred`
  array (0.4.0, §15.1).

**`lead`.** Per tier row:

| value | meaning |
|---|---|
| k ≥ 0 | the offset of the row's Clump Lead in its Analysis's clump slice; its own offset when the row is a Clump Lead |
| −1 | **absent**: an observed row of a clumped Analysis whose variant the LD Store does not hold (an Absent variant, ld-store §8), off its Variant Set or not a variant it spells; chromosome X, Y and MT rows of an autosomal LD Store among them, and the Y or MT rows of an ancestry with no Y or MT Store |
| −2 | **imputed**: an imputed row of a clumped Analysis; never clumped, since an imputed z comes from the observed ones through LD |
| −3 | **ambiguous**: an observed row whose identity is ambiguous (above) |
| −4 | **not clumped**: every row, observed or imputed, of an Analysis that was not clumped |

The markers are decided in that order of precedence: −4, then −2, then −3, then −1. A row with
lead L ≥ 0 has, in its Analysis's clump slice: `lead[L] = L`; row L is observed; row L precedes it
in the order above, or is it; the two are on one chromosome and less than W apart; and, for a
member (L not its own offset), r̂² with its lead above the entry's `r2`. Every Clump Lead is a
row the LD Store holds; a row it does not hold is −1, **never its own lead**.

**`r`.** Per tier row, the row's signed r with its lead, **as the LD Store's own code**: r̂ =
code / `r_scale`, at the `r_scale` of the `ld_stores` entry its Analysis is clumped as keys (its
`assigned_ancestry`, or `unassigned_as` where that is blank), never a release-wide scale. The code is the one the LD Store returns, a copy: `clump`
returns r = code / `r_scale`, which `REncoding.quantise` (`opengwasdb/ld/format/encoding.py`)
turns back into that code exactly, and it is never re-quantised at another scale (ADR 0097,
ADR 0090). It is signed to the release's A1 of the row and of its lead (on a 0.4.0 release, to their ALT). A Clump Lead holds
+`r_scale` (r = 1). A row whose `lead` is negative holds −32768, the LD Store's reserved code,
which is never a correlation.

**Attributes.** The group's `clumps` attribute is a JSON object. Every key is required. A
Hybrid's two components each record their own rows' counts.

| key | type | meaning |
|---|---|---|
| `configuration` | string | `"default"` |
| `threshold` | float | `5e-08` |
| `tier_rows` | int | the rows of the tier the arrays are parallel to |
| `score` | string | `"abs(z)"`: \|z\| taken from the tier's `z` (*Order*, above) |
| `ties` | string | `"store_variant_index"` |
| `kb` | int | `8000`; `10000` on a release clumped before opengwas/opengwasdb#566 |
| `join` | string | `"r2_gt_distance_lt"`: r̂² > r2 and d < W (ld-store §9) |
| `markers` | object | `{"absent": -1, "imputed": -2, "ambiguous": -3, "not_clumped": -4}` |
| `ld_stores` | object | one entry per Assigned Ancestry clumped, keyed by its `assigned_ancestry` value (below) |
| `ld_stores_y` | object, optional | one entry per ancestry given a Y Store, keyed as `ld_stores` is: the Y Store's identity (below); `{}` where none was given. The step always writes it (from #519). A group without it, as the 15 Stores clumped before #519 are, was clumped with no Y Store: its Y rows are absent, which `clumps.greedy` holds (ADR 0109, decision 5) |
| `ld_stores_mt` | object, optional | one entry per ancestry given an MT Store, keyed and read as `ld_stores_y` is; `{}` where none was given. The step always writes it (from #519, part 2). A group without it was clumped with no MT Store: its MT rows are absent, which `clumps.greedy` holds |
| `unassigned_as` | string or null, optional | the ancestry the Unassigned Analyses were clumped as, a key of `ld_stores`; null where they were not clumped. The step always writes it (from opengwas/opengwasdb#566). A group without it reads as null |
| `not_clumped` | object | the Analyses not clumped, by reason: `no_assigned_ancestry` (int, a blank `assigned_ancestry`) and `no_ld_store` (object: per `assigned_ancestry` value the mapping did not hold, the count of its Analyses, an int) |
| `opengwasdb` | string | the package version that wrote the component, the LD engine included |
| `created_at` | string | ISO 8601 UTC |

An `ld_stores` entry identifies its LD Store by what a reader can recompute from the store
itself; LD Stores have no release id (ADR 0106 §4).

| key | type | meaning |
|---|---|---|
| `name` | string | its `panel.id`, such as `hgdp1kgp-v2-EUR` |
| `kind` | string | `"ld_store"` or `"genotype_store"`: the root attribute its provenance was read from |
| `format_version` | string | its own `format_version` |
| `samples_sha256` | string or null | its `panel.samples_sha256`; null only where it records null (ld-store §7) |
| `provenance_sha256` | string | the SHA-256 of its root provenance record, as the UTF-8 bytes of `json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)`: the identity |
| `location` | string | the path or URL the step read it from; information, not identity |
| `reference_assembly` | string | its own, equal to the release's |
| `n` | int | its `panel.n` |
| `k` | int | its `adjustment.k` |
| `t_far` | float | its recorded t_far |
| `t_partner` | float | its recorded t_partner |
| `near_bp` | int | its recorded `near_bp` |
| `far_bp` | int | its recorded `far_bp` |
| `r_scale` | int | its `encoding.r_scale`: a row's r is its code / this |
| `r2` | float | the r² clumped at, equal to `t_far` |
| `analyses` | int | Analyses clumped against it |
| `rows_clumped` | int | observed rows of this component given to `clump` |
| `rows_absent` | int | of those, rows marked −1 |
| `rows_ambiguous` | int | rows of this component marked −3 |
| `indel_rows_by_sorted_spelling` | int | of `rows_clumped`, indel rows looked up by a sorted spelling an insertion and a deletion share |

An `ld_stores_y` or `ld_stores_mt` entry holds the keys of an `ld_stores` entry from `name` to
`r2`, read the same way from the Y or MT Store, and no row counts: the ancestry's `ld_stores`
entry counts every row of its Analyses, the Y and MT rows among them. Its `r2` is the r² its Y or
MT rows were clumped at, its own `t_far`.

**Reading.** The Store Reader reads the Clumps, `TopHitTier.clumps` beside `TopHitTier.read`
(`ogquery/top_hits.py`), which reads the tier they are parallel to: `lead`, `r`
and the `clumps` attribute, of the tier or of one Analysis's slice, refusing a group not laid out
as above by name (`MalformedClumps`). It reads them only where the release declares them:
`StoreRelease.top_hit_tiers` hands `TopHitTiers` the manifest's `clumps` entry, and a group the
manifest does not declare, or a declaration with no group, is refused by name, never read and
never silently ignored. The step's validation rules read through it (#418), and
#419's Top-Hit Query builds on it. #475 moves the Store Reader into the `ogquery` package; the Clumps follow the
reader. A reader reads `lead` and `r` only in a release that declares `clumps` (§2). A Clump
Lead's members are the rows whose `lead` is its offset. A row whose `lead` is negative belongs to
no clump and is reported as what its marker says, never as a lead of its own: an absent row is
not a locus the LD Store saw, and an Analysis marked −4 has no stored clumping at all, which a
query answers by clumping on the fly or by refusing, naming the reason (#419), never by returning
its unclumped rows as leads.

**Written last, and in place.** The component is written by one entry, the CLI command
`opengwasdb clump` (component `clumps`, layer 4, since it imports `opengwasdb.ld.query`; no
builder calls it). The Store Release Build in opengwas/opengwasdb-stores runs it after the build
and after any completion, passing its Assigned Ancestry → LD Store mapping
(opengwas/opengwasdb-stores#454). An existing 0.3.0 release gains it in place (#420, on the
Stores opengwas/opengwasdb-stores#498 rebuilds at 0.3.0, once a query reads the Clumps, #419;
§1.1), the one in-place addition that
carries Analytical Metadata (§21.4, ADR 0106 §10): the group, then `analyses.tsv` and
`overview.html`, then the manifest's `clumps` entry. Writing it again replaces all four, and
first removes the `clumps` entry from every manifest of the release, so a rerun interrupted
part-way leaves a group no manifest declares, which `clumps.declared` fails, rather than a
declaration of columns and arrays the new run has not finished writing. The
`release_id` and the `format_version` do not change. The command prints one JSON object of what it did: `store`, `seconds`,
`analyses` (in `analyses.tsv`), `clumped` (Analyses clumped), `n_loci_5e8` and `n_unclumped_5e8`
(totals over the clumped Analyses, `null` when none was clumped, never a 0 that would claim no
locus), `markers` (rows holding each marker, every component together), `not_clumped` (as the
attribute records it) and `ld_stores` (each mapped ancestry's entry, without its row counts). It
refuses, exiting 1 and naming the Store or LD Store and why, everything *Refusals* lists and an
LD Store that does not open or does not record a value its entry copies. A Reference Completion of a release that carries Clumps writes a
release without them, without the `clumps` entry and without the two columns, since it rewrites
the tier; the Store Release Build then runs the step again.

## 19. Query result contract

A query returns an association record (`ogquery.associations.Associations`):
parallel arrays read as a mapping, keyed `variant_index`, `analysis_index`, `z`,
`se`, `beta`, `pval`, `eaf`, `n` (below) and `association_status` (ADR 0020,
ADR 0070, ADR 0104). A Dense grid stores no association at a missing cell, so a
Dense result omits them; a Ragged sequence stores a row for every attempted
pair, so a Ragged or Ragged Overflow result returns such a row as `missing` (§15).

`beta` and `pval` are derived, never stored, by one function of the record's
`z` and `se` (`ogquery.stats.association_statistics`, ADR 0104),
on every layout and every query method alike:

| Value | Derivation | dtype |
|---|---|---|
| `beta` | `z * se`, on the Stored Effect Scale | `float64` |
| `pval` | two-sided, `erfc(\|z\| / sqrt(2))` | `float64` |
| `log10_p` | log10 of `pval`, computed in the log domain | `float64` |

- Where z or SE is NaN -- a missing association -- all three are NaN.
- Where SE is infinite (a release before format 0.2.3 may hold one; ADR 0068),
  all three are NaN, never infinite: such an SE is an error, so neither `z * se`
  nor the p of z alone is a value.
- `pval` is subnormal from |z| = 37.5 and 0.0 from |z| = 38.5, where p is
  below float64's range. `log10_p` stays finite and exact there (at |z| = 47.8
  it is -497.92), so rank and display by `log10_p`.

`log10_p` is not a key of the record. Resolved rows (`resolve_rows`) carry
`beta`, `pval` and `log10_p`, all three from the same function.

Query results SHOULD expose:

| Field | Required when |
|---|---|
| variant identity | always |
| analysis identity | always |
| z | always when available |
| se | always when available |
| beta | always, derived as `z * se` (above) |
| p-value | always, as `pval` derived from Z, with `log10_p` on resolved rows (above) |
| stored_effect_scale | always or through Analysis metadata |
| association_status | Reference-Completed releases |
| query_component | multi-component releases |
| eaf | when stored/requested |
| info | when stored/requested |
| sample size | when stored/requested |

A Ragged release with an `n` plane (§6a) adds `n` to **every** query result --
`float64`, NaN where the build was given no N for the pair, and present on an
empty result too, so "this release holds no sample sizes" and "no rows" never
read alike. A release without the plane never has the key. The CLI's resolved
output prints an `n` column after `eaf` and before `association_status` (`.` where
missing) only for such a release (ADR 0067); with the score columns below, it comes first.

A 0.4.0 Dense or Hybrid release that keeps per-variant N (§6a, §8) adds `n` and `n_basis`
to every query result, empty ones too (ogquery ADR 0006):

- a `variant_level` Analysis's row has its stored N (`stored`), or, where none is stored
  for it, an imputed row included, its Analysis's `sample_size` (`fallback`);
- any other Analysis's row has its `sample_size` (`analysis_level`).

That fallback is the recorded `sample_size`, never `completion_reference_n`: the reference
N is `effective_n`'s alone (ogquery ADR 0006 §2, as applied to ogquery#66; #597; contract
bundle 0.4.0 version 9).

**A 0.4.0 Reference-Completed release adds `r2_pred` and `effective_n`** (epic #556,
§15.1, §12.2) to its query results, Analysis, by-variant and top-hit alike. Both are
`float64`:

| Key | Imputed row | Any other row |
|---|---|---|
| `r2_pred` | the decoded score, `code / 254` | NaN |
| `effective_n` | `reference_n × code / 254`, the Analysis's reference N (§8: its `completion_reference_n`, #587; in a release without that column, its `sample_size` only where both rules give it: the release keeps no per-variant N, or the Analysis is `analysis_level`; an imputed row whose reference N is blank, malformed or unrecorded is refused, #597) times the code, then divided by 254, in `float64` | NaN |

`effective_n` is rounded once, multiplied and then divided, so every writer and reader
gets the same bits; `sample_size × r2_pred` rounds twice and can differ in the last bit
(19685.03937007874 against 19685.039370078743 for 25,000 and code 200). An observed row
keeps its `n` as before; `effective_n` never replaces it, and it is not a participant
count (§8). The score is decoded in one place, and both keys are derived
after the returned rows are chosen. Filtering to observed rows tests the code against
`255` without decoding it.

`query --format json` prints that record, one JSON object per association, as
an array: `variant_index`, `analysis_index`, `z`, `se`, `beta`, `pval`,
`log10_p`, `eaf`, `association_status`, `n` when the release carries it in
its integer form, and `r2_pred` and `effective_n` on a 0.4.0 Reference-Completed release
(above; `null` on a row that is not imputed). `log10_p` rides beside `pval` because `pval` is 0.0 where p
underflows. The resolved TSV prints `beta` after `se`, and its `p` column is
`pval` to three significant figures, or `<1e-300` where `log10_p` is below -300.
On a 0.4.0 Reference-Completed release the resolved TSV adds `r2_pred` and `effective_n`
just before `association_status`: each value in its shortest exact decimal form, and the
reader's `.` on a row that is not imputed. A release before 0.4.0, and an Observed-Only one,
has neither column. One rule places every optional column: after `eaf`, in the order `n`,
`r2_pred`, `effective_n`, and before `association_status`, which is always the resolved
TSV's last column, so a filter on the last column (`$NF`) reads the status on every release.
A 0.4.0 Reference-Completed release's columns therefore end
`… p  eaf  [n]  r2_pred  effective_n  association_status` (#556; until then the two
scores followed `association_status`).
The output is RFC 8259 JSON, so it never holds `NaN` or `Infinity` as a bare
token. A cell that is not there is `null`, and ±inf is the string `"Infinity"`
or `"-Infinity"`, because an infinite value is a value (§15) and a `null`
would be indistinguishable from the missing cell beside it (issue #394).

**A 0.4.0 query's diagnostics in JSON** (issues #517, #524). `query --format json`
prints, on a 0.4.0 release as on every other, the array above: one object per association,
`[]` when there is none. A 0.3.0 release's bytes are unchanged; a 0.4.0 release's objects add
`cpra` and `rsid` (below). A diagnostic is not an association, so it is
never an element of that array, and the answer has no other top-level shape. Each
`RsidAlias` and `VariantMiss` (§4.0) is printed to **stderr** as one line holding one
JSON object, in the order the identifiers were asked, aliases and misses interleaved as
they arose:

| `kind` | The other keys, in this order |
|---|---|
| `"rsid_alias"` | `identifier` (string, as asked), `rsid` (string, `rsM`), `release_id` (string) |
| `"variant_miss"` | `identifier` (string), `release_id` (string), `reason` (string, `"swapped_alleles"`, `"indel_absent"`, `"position_absent"`, `"cpra_absent"` or `"rsid_absent"`), `cpra` (string or `null`), `variant_index` (integer or `null`), `cpra_normal_form` (the release's `cpra_normal_form` object, §2) |

Every key is present on every line; a `null` is a field §4.0 gives as `None`. A line that
is not such an object is the log's, never a diagnostic. A query with no diagnostic
prints none. The resolved TSV prints the same diagnostics to stderr as text (§4.0). A
release of the 0.3 series or earlier gives neither diagnostic.

**Every identifier asked is answered, aliased or named** (#544). A query that names
identifiers (`query-phewas`, `query-lookup`) on a 0.4.0 release never leaves one silent:
each gave rows, or an `rsid_alias` line (rows, for the current rsid), or a `variant_miss`
line, in the order asked, aliases and misses interleaved, a repeated identifier reported each
time. An empty answer for a variant the Store does not hold is a miss, never "no
association". Every miss comes from the Store Reader's answer's `misses`, the five reasons
of §4.0 (ogquery 0.16, #583); the CLI names none itself. Of identifier misses, the command exits `1` only when **every**
identifier asked is a miss, with the lines on stderr and `[]` (or the TSV header) on stdout; a
partial miss exits `0`. Other refusals (an unknown Analysis, an unstored threshold) also exit
`1`, with their own message. A variant the Store holds that has no association in the
Analyses asked is not a miss: the answer is empty, the command exits `0` and prints no
diagnostic.

A `null` `eaf` therefore says the frequency is not available, not that the
association is: `association_status` says the association is `missing`. An
`eaf` is `null` wherever the cell holds no frequency -- on every cell of a
release with no association-frequency plane, except an imputed one, whose
`eaf` is the LD Reference Panel's where the release carries Reference EAF
(§9, ADR 0036).

**Variant identity in a 0.4.0 result** (*introduced in 0.4.0*; issue #517, ADR 0108).
A variant is named in a result by its `cpra`, `ref` and `alt` (§4.0), and every signed
statistic and `eaf` in it is for `alt` (§5, §9). A resolved row, a `variants_table()` row
and a variant-only read (below) carry `chromosome`, `position`, `ref`, `alt`, `cpra`,
`rsid` and `source_cpra`, in that order, which is the Variant Table's (§4.0) without its
`variant_index`, and no `effect_allele`, `other_allele` or other per-row orientation flag
(ADR 0108's query contract: "no per-row orientation flag"): the effect allele is ALT on every row, which the release states
once, and an `Associations` answer carries its release's `cpra_normal_form` (§2), so a
tool joining two answers can call `require_joinable` (§21.2). A 0.4 reader answering a
release of the 0.3 series or earlier keeps that release's columns (`alid`,
`effect_allele`, `other_allele`, `source_alid`), signed for A1, and its answer carries
the form derived from its stamp. The CLI's resolved output prints the same columns
(opengwasdb-stores' query walkthrough documents them): TSV `analysis_id`, `analysis_label`,
`rsid`, `chromosome`, `position`, `cpra`, `ref`, `alt`, `z`, `se`, `beta`, `p`, `eaf`, `n`
(where the release has it) and `association_status`, with `.` for an rsid the variant has
none of, and `rsid` always present (`--variant-info` adds nothing); JSON rows add `cpra` and
`rsid` (`null` for none) to the keys above. A release of the 0.3 series prints `alid`,
`effect_allele` and `other_allele` as before. A miss is §4.0's: no row, and a
`VariantMiss` diagnostic for the five the Store Reader records.

Reference-Completed queries include imputed associations by default. Query APIs MUST provide an Observed-Only mode that excludes imputed associations.

**An Analysis the release does not hold is refused** (#474, the owner, 24 Nov 2026). Every
query that names an `analysis_id` -- `analysis()` (with or without an Indexed Variant
Subset), `lookup()`, `top_hits(analysis_id=...)`, `rho()`, `rho_row()` and `rho_matrix()`
-- raises `UnknownAnalysisError` naming it, on every layout, before reading anything; a
`lookup()` naming one unknown Analysis among known ones raises too. An empty answer would be
indistinguishable from "no association". `range_by_analysis()` names a region, not an
Analysis, and answers the Analyses whose Trait position falls in it.

**A Hybrid's Rho Matrix is its Dense Component's** (#496). `build-dense-rho` takes the
Hybrid release and writes `dense/data.zarr/rho`, estimated by the Dense builder over the
component's grid (through the shared Variant Axis from 0.3.0, through the component's own
Variant Table on 0.2), from its observed associations as the Association Reader reads
them: an imputed one is not observed, and a Reference-Completed component without its
imputed mask (0.3 series and earlier, 0.2 included) or its `r2_pred` (0.4.0, §15.1) is
refused (§15). Given the Dense Component -- by `dense/` or by any path that resolves to it, a symlink included -- it refuses and names the Hybrid release to
give instead; it refuses a Ragged release. Neither `manifest.json` changes, as a Dense
release's does not. An Analysis with no observed association in the Dense Component, an
**Overflow-only Analysis**, has no Rho: the group records exactly these as
`overflow_only`, a list of distinct `analysis_index` values, ascending (`[]` when there
are none), read strictly: any other value is refused, not coerced. Membership is a fact
of the component, not of null support: an Analysis observed only at rows thinning drops
has no support and is a Dense Analysis. The packed triangle keeps its slots for every
Analysis, as a Dense release's does. `rho()`, `rho_row()` and `rho_matrix()` raise
`OverflowOnlyAnalysisError` naming one, after `UnknownAnalysisError`, never answering NaN
for it; a row or the whole matrix leaves them out. Without a Rho Matrix they answer
empty, as a Dense release's do. A Dense Component's Rho group whose record is absent or
malformed is refused by the reader, and fails `rho.overflow_only`, which also fails a
record that is not exactly the set the association scan finds.

`build-dense-rho` reads the grid in one banded pass and estimates the pairs on every CPU
the process may use unless `--n-workers N` says otherwise (#599), each pool capped by a
quarter of available memory beside what its parent holds: the per-pair MLE's batches,
their results and the joined estimates are counted in the parent's share. The matrix
does not depend on the count.

Detailed Reference Completion Quality is not joined onto every imputed association by default. Query APIs MAY expose it when requested.

### Variant-only reads (issue #484)

A caller that wants variants, not associations, asks the query facade (every layout, every
readable `format_version`) for them, and does not read `variants_table()`, which builds
every variant in the release, or a Store file by name:

| Method | Answers |
|---|---|
| `variant_count()` | the number of variants in the release, an `int` (the Variant Axis's length) |
| `variants(identifiers)` | the rows for rsIDs or ALIDs (rsIDs or CPRAs on a 0.4.0 release), a `dict` keyed by `variant_index`, ascending |
| `variants_in_range(chromosome, start, end)` | the rows at a position in `[start, end]` on `chromosome`, keyed the same way: the rows `range_phewas` reads |

A row is a `variants_table()` row, spelt as it spells it (`alid`, `chromosome`,
`position`, `effect_allele`, `other_allele`, `rsid`; on a 0.4.0 release the columns above); each method equals `variants_table()`
filtered to the rows asked. They resolve through the Variant Axis `lookup` and
`range_phewas` use, and add no index. An identifier the release lacks is absent, not an
error; an rsID naming several rows gives every row, as `lookup` does, and a cell naming
several rsIDs (`rs1;rs2`) is one name, whole (§4). A range ending before it starts, or on a
chromosome the release lacks, answers no rows; a chromosome the release cannot spell is
refused. From 0.3.0 none reads `variants.tsv.gz`, and none loads pysam or sqlite3.
`opengwasdb.store.query_digests` digests all three (`variant_reads`), so the rewrite's proof
and the golden contract (#474) compare them.

### The Store Reader contract (issue #474)

`tests/store_reader_contract/` is the contract every reader of format 0.3.0 is held to:
nine small 0.3.0 Store Releases (Dense, Ragged and Hybrid, each Observed-Only and
Reference-Completed) and, for each, what it answers -- every question
`opengwasdb.store.query_digests.questions` asks, rendered as digests and as readable rows
(`release_answers`). The refusals asked are `top_hits`, `analysis()` and `lookup()` of an
Analysis the release does not hold (`UnknownAnalysisError`, above), a range on a
chromosome no ALID can spell (`UnsupportedChromosome`) and, on Dense and Hybrid,
`top_hits` at a threshold looser than every stored tier (`UnstoredThresholdError`, §18). A refusal is
its type and the values it names (`fields`: the `analysis_id`; the `chromosome`; the
`threshold` and the `stored` thresholds); its message is informative. A reader in another
language compares the readable rows; the digests are the Python readers'. Every value is
compared exactly but `pval` and a resolved row's `log10_p`, which are the reader's libm
(`erfc`, `erf`, `log`, `log1p`) and differ between C libraries in the last ulp: they are kept
as numbers beside the digests, and compared, there and in the readable rows, to within four
float64 ulps (relative `4 * 2**-52`), NaN equal to NaN. The rewrite's proof, whose two sides
one build reads, compares them exactly. Its `VERSION`
names the bundle's version and the `format_version` its releases are; its README names what
each release exercises. Two of its states are ones the validator refuses at 0.3.0 and a
reader still meets, an infinite SE (above) and a tier without `analysis_offsets` (§18).
The bundle is read through the Store Reader alone, `open_release(path)` with no Variant
Table reader: a 0.3.0 release needs none, and its table refuses every read (§1.1, ADR 0105
§7). It loads none of pandas, scipy, pysam or sqlite3.

**Format 0.4.0 (issue #576).** `tests/store_reader_contract/0.4.0/` is the same contract for
every reader of format 0.4.0: six small 0.4.0 releases (Dense, Ragged and Hybrid, each
Observed-Only and Reference-Completed), each spanning four chromosomes (1, 2, X and MT),
and the answers to the same question set, which on a 0.4.0 release asks by CPRA and rsid.
Each is what the builders write from one set of inputs, nothing planted after: CPRAs
either side of the CPRA sidecar's 24-byte key and over 100 bytes, rsids absent,
multi-allelic, disputed and merged (§4.0), `source_cpra` in each state, the Clumps of the
5e-8 tier (§18.1), a Rho Matrix with interior estimates, an Overflow-only Analysis and an
Indexed Variant Subset. Beside the releases it holds the Byte Genome they were built
against and the local LD they were completed and clumped with, built from one set of
genotypes: an LD Store, and a Genotype Store holding MT from its own keep, so its t_far
differs by chromosome; a reader gives the Genotype Store's pinned inputs their recorded
mtime before opening it. A 0.4.0 release holds no state the validator refuses. The
question set does not yet ask a merged rsid, record an answer's `aliases` and `misses`
(§4.0) or read the Clumps, so the contract test asks them of every 0.4.0 release itself;
a reader in another language reads them from the bundle's README.

## 20. Validation rules

Validators MUST check at least:

- `manifest.json` contains required fields;
- `reference_assembly` is single-valued across the release;
- canonical variant identity is valid and unique within the Store Variant Table;
- signed statistics have been normalised to canonical allele orientation;
- from `format_version` 0.4.0, every key is a CPRA normal by shape and named once, the
  manifest declares its `cpra_normal_form`, the reference sequence it was formed against
  and what forming it dropped, and, given that Byte Genome, a sample of its REFs and
  indels agree with it (§4.0, §20.0a);
- `se >= 0` for all finite SE values, and, in a release before `format_version` 0.2.3, a
  **warning** — not a failure — when it holds an infinite `se`, naming the cell count and up to
  five Analyses holding one: such a release stored an SE above a `float16` plane's range as
  `+inf` beside a finite Z, so `z × se` is infinite although the source's beta was finite
  (issue #337); a query reads `beta` and `pval` there as NaN (§19, ADR 0104). From 0.2.3 a release holding any SE above 65,504 — `+inf` or an exact
  exception — **fails**: it stores no such association (§15, issue #338);
- from `format_version` 0.2.3, `analyses.tsv` (a Hybrid root's included) records
  `n_missing_se_out_of_range` as a non-negative integer on every row; below it the column may
  be absent or blank, and a value it holds is still a non-negative integer; and a Hybrid
  root counts at least what its Dense Component counts, Analysis by Analysis (§7a);
- Z and SE missingness is consistent, each read through its own plane's missing marker (§6a, §15);
- each statistic plane's dtype matches the `encoding` the manifest declares, and a plane with a declared `kind` this build does not implement fails the release rather than being decoded (§6a);
- every out-of-range Z cell has an entry in the plane's overflow table, and the table describes no other cell (§6a) — a lost entry is the *largest* |z| in the store, which is the one value that must never read as something plausible instead;
- Stored Effect Scale values are in the controlled vocabulary;
- Dense arrays match declared dimensions;
- Reference-Completed releases declare LD Reference Panel and Reference Completion Method;
- Reference-Completed Dense axes match the Reference Variant Set;
- imputed mask is consistent with Z and SE;
- Ragged Reference-Completed regions include all Reference Variant Set variants within completed boundaries;
- top-hit indexes, when present, are consistent with the **decoded** `z`, `se` and `eaf` planes — decoded, because an index built from raw codes and one built from values a query returns are indistinguishable until they are compared against the plane the query reads;
- the Clumps of the 5e-8 tier, when present, are declared, parallel to their tier and say what §18.1 says they say (ADR 0106). Each silent failure has its rule: a row dropped from the arrays (`clumps.structure`); Clumps left beside a rewritten tier, which cannot happen because every tier is written by `top_hits.write_index`, which replaces the tier group whole (`create_group(replace=True)`, `opengwasdb/store/arrays.py`) and deletes `clumps/` with it — on every Dense, Ragged and Hybrid build and completion — while a `clumps` manifest entry or columns left behind without the group fail `clumps.declared`; an absent row made its own lead, or a present one marked absent (`clumps.reclump`); an imputed row clumped, an ambiguous indel looked up, or a marked row given an r (`clumps.markers`); a lead weaker than its member, as raw p's underflow gives, or a member outside the window or under r2 (`clumps.greedy`); an Analysis with no LD Store counted as 0, or one with an LD Store left unclumped (`clumps.ancestry`); counts that disagree with the arrays (`clumps.counts`); the wrong LD Store, threshold or window recorded (`clumps.structure`, `clumps.reclump`); a group the manifest does not declare, as an interrupted step leaves, or Clumps on a release of a format before 0.3.0 (`clumps.declared`);
- `analyses.tsv` contains exactly one row per Analysis, covering every `analysis_index` referenced by `index.sqlite` (this is the one place SQLite cannot enforce the relationship as a foreign key, since `analyses.tsv` is a separate file);
- `regions.tsv`, when a Ragged release carries or declares one, is declared by the manifest's `regions` entry exactly when it is present, has the SHA-256 that entry names, parses as a region table and names only Analyses the release holds (§2, §17, issue #430);
- `index.sqlite` does not contain an `analyses` table, nor a `variants` table (§1, issue #128); from 0.3.0 it holds `completion_quality` and nothing else, and ships only where that table does (§1, ADR 0102);
- in the 0.2 series, `variant_alid_bytes.npy` holds one entry per ALID narrow enough to index, and no key in it is shared by two variants — a shared key is what silently truncating an over-wide ALID produced, and it makes one variant answer another's lookup (issue #127);
- from `format_version` 0.3.0, the ALID sidecar (§4) names every row of the Store Variant Table by that row's ALID, indexes every ALID, however long, and orders its keys by the full ALID bytes: a row it names wrongly answers another variant's lookup, and a row it leaves out answers its own with nothing;
- from `format_version` 0.2.2, every indel row of the Store Variant Table spells its ALID as the row records its orientation: `A1` is its `effect_allele` and `A2` its `other_allele`, and a lifted variant's `source_alid` spells the same allele first, a lift complementing an allele but never changing its length (§4, ADR 0079). An indel spelt sorted where its reference sorts second reads as the insertion of the same sequence; a 0.2.0 or 0.1.0 release, which sorts every indel, is not judged by this rule;
- `original_sd_method`, `ancestry_assignment_method` and `eaf_scope` values are in their controlled vocabularies (ADR 0029, ADR 0030, ADR 0036);
- an Analysis whose `original_sd_method` carries an SD magnitude records it in `original_sd`, finite and positive (§7a, ADR 0084, issue #366): a blank one is what a Ragged SSF build that stored its source's standard errors undivided wrote, and nothing else in a Store shows it;
- every rsid in the Store Variant Table is resolvable through the rsid search index (§1) — a release that carries rsids it cannot resolve fails silently at query time, so the check is on coverage, not merely presence (issue #109);
- `eaf`, when present, has the same shape/length as `z`/`se`, and its **decoded** values hold no finite value outside `[0, 1]` (ADR 0036) — decoded, because an `int8` residual plane's raw bytes are codes and checking those would pass every store while saying nothing about what a query returns;
- `variant_index` is **strictly increasing within every Analysis's segment** in a standalone Ragged or a Hybrid Overflow CSR (§11): an out-of-order segment makes the variant-side binary search answer with a plausible, wrong row, and a repeated one is a second association at a variant that Analysis already holds. It is checked on every release, not only on ones this build wrote. The check MUST be bounded and MUST NOT materialise the array: it reads the sequence in windows, the association scan's (§20.0, within one 1 GiB decoded budget), carries the preceding cell across a window boundary and resets at each Analysis boundary, so peak memory is the window and the per-Analysis offsets (`O(n_analyses)`), independent of the association count. The error names the first offending Analysis and says which of the two it found — a decrease, or a repeat;
- the variant-centric index MUST be present on every Ragged component (a Ragged Store Release or a Hybrid Overflow) in the 0.2 series, agrees with the Analysis-sorted component and is recorded in `provenance.ragged.by_variant`: its `offsets` array is `n_axis + 1` direct offsets spanning `[0, N)`, each variant holds exactly as many index rows as the component holds at that variant, `analysis_index` is non-decreasing within each variant's block and names a real Analysis, `eaf`/`imputed`/`n` are present on both sides or neither, and the cell contents match the Analysis-sorted planes (§11.1, ADR 0060);
- the `eaf` plane, its `eaf_baseline`, its exception table and its `eaf_reference` agree with the plan the manifest declares (§6a): a residual-coded plane has a baseline the length of its component's variant axis and an exception table, a plane of any other kind has neither, every exception cell has an entry and the table describes no other cell, and a component carrying `eaf_reference` declares it, carries an imputed mask, holds one entry per variant of its axis, and holds only frequencies in `[0, 1]`;
- the `n` plane is present exactly when the `encoding` block declares one, in the declared dtype, beside any `se` plan (ADR 0117 lifted ADR 0067 §4's `float16` rule); its length equals the CSR's; every code is a count from 1 to `2³² − 2` or the missing code; a Ragged release's plane holds at least one N, since an all-missing plane reads exactly like a release without one, while a Hybrid's Overflow plane may hold none, where every flagged Analysis's rows are on its Dense Component's panel (§6a); every Analysis holding an N declares `sample_size_scope=variant_level`; every imputed row holds the missing code (§15.1); and the by-variant copy is present on both sides or neither and its sampled cells equal the CSR's (§6a, §11, ADR 0067). The read is windowed, never the whole plane;
- the `se` plane, its `se_coefficients` and its exception table agree with the plan the manifest declares (§6a): a residual-coded plane has finite `float32` coefficients of shape `(n_analyses, 2)`, a sorted duplicate-free exception table whose positions lie inside the plane and whose entries are exactly the cells marked `-127`, and a complete `eaf` plane beside it; a `float16` plane has none of those arrays, and carrying one is a failure rather than a harmless relic;
- `eaf_scope` (per Analysis) and the `encoding` block's `eaf` kind (per release) agree — a release declaring no plane while an Analysis declares `eaf_scope=association`, or the reverse, is rejected (§9, issue #106);
- each Analysis's completion metadata describes its own cells: an Analysis declaring a nonzero `completion_n_imputed_total` holds at least one imputed cell, one that holds imputed cells declares them, and a blank `completed_against` with a nonzero count is rejected. `completion.declaration` is that categorical comparison, and it is what an ancestry-match filter (ADR 0028) applied to one and not the other looks like from outside, including the `eaf_scope` derived from the count. `completion.imputed_total` is the exact one (#362): `completion_n_imputed_total` equals the cells the imputed mask marks. It is the mask's count, not the sum of the Analysis's `completion_quality` `n_imputed`, which counts each block's own fills — a cell two LD blocks fill is counted by both blocks but is one cell (and none where their fills disagree, the duplicate rule of ADR 0072), so the sum can exceed the total, never fall below it. It fails an Analysis whose declared total differs from the mask's count in either direction, including where one is zero;
- every Analysis with `eaf_scope=association` carries EAF orientation evidence (§9.1, issue #115) **unless no component of the release declares an `eaf` plane**, in which case its frequencies are the panel's alone and there is no column to check: a blank `eaf_orientation` fails, since a frequency column that has never been checked is indistinguishable from one reported against the other allele; a recorded `failed` fails; `unverified` warns; and `analyses.tsv` and `manifest.json` MUST agree on the outcome recorded for each Analysis;
- every recorded `effect_consistency` outcome describes the build's check of each stored z against its source's p-value (§9.2, #510): a recorded `refused` fails, a `passed` carries its measurement and a `skipped` its reason; a blank outcome, or some of the five columns without the others, fails; a release with none of them warns, since a release built before builds ran the check says nothing about whether its effects are on the scale they claim. On a genome-wide release (`association_coverage` `gwas`), an Analysis with more than 30% of its observed associations at 5e-8 fails (`associations.z_plausible`): its effects are on another scale;
- the Zarr on-disk format matches `format_version`: a 0.1.0 release has Zarr v2 metadata (`.zarray`/`.zgroup`, `zarr_format: 2`) and no `zarr.json` anywhere; a 0.2 release (`0.2.0`, `0.2.1` or `0.2.2`) has Zarr v3 metadata (`zarr.json`, `zarr_format: 3`) and no v2 metadata anywhere, and every array uses the `sharding_indexed` codec. A half-converted release — one manifest, two formats — is invalid (§10a, ADR 0057);
- a 0.2 release is stamped the lowest `format_version` its features use, for every release and component, a Hybrid's outer release included: 0.2.2 when its indel ALIDs are spelt reference first (which its stamp declares and `variant_table.indel_order` holds it to), whether or not it carries `regions.tsv`; otherwise 0.2.1 when its manifest declares `regions.tsv`, and 0.2.0 when it does not (§21.3, issues #430, #381);
- an Indexed Variant Subset, when present, is self-describing and agrees with the release it indexes (§10b): the only entries under `data.zarr/indexed_subsets` are published subset groups — no staging or replacement directory, no unknown name, no non-group entry and no explicit empty group — and each group records a name, profile, encoding and source identity matching the release. It carries exactly the arrays its declared encoding and the release's Completion State define — an Observed-Only release's index has no `imputed`, a Reference-Completed release's must; a release declaring reference EAF carries `eaf_reference`, and one that does not carries none; `imputed` holds only 0 and 1 (0.3 series and earlier), and a 0.4.0 release's index carries `r2_pred` in its place, holding 1 to 254 only on cells with Z and SE present and 255 on every other, never 0 (§15.1); `variant_index` is stored `int32` and is non-empty, sorted ascending, unique and in `[0, n_variants)` — a zero-variant subset is not an index and is rejected even when its planes are zero-length; every array's inner chunk and shard match the format's `ArrayRole` policy (the layout is derived, never an attribute); its Analysis-major planes have shape `(n_analyses, n_subset_variants)` and the declared dtypes; `eaf_reference` holds one entry per indexed variant when declared; its side tables are sorted, unique and in range; Z and SE missingness agree within the index; no imputed cell is missing; the `imputed` mask (0.4.0: `r2_pred`) and `eaf_reference` equal the release's own; and every **decoded** indexed Z, SE and EAF equals the authoritative primary-plane cell at that Store Variant Index. This is the **standalone** `validate` contract and it is exhaustive. The build's own staged publication gate is narrower and documented: exhaustively it checks only the enumerated structural rules -- self-describing identity and attributes, the exact array set, shapes and dtypes, the inner-chunk/shard layout, the full Variant Index (dtype, non-empty, sorted, unique, in bounds), counts and provenance, and the small side tables' structure and remapping (with the per-variant `eaf_baseline`/`eaf_reference`) -- while the `imputed` mask domain and agreement, Z/SE missingness, and decoded Z/SE/EAF values are compared over a documented deterministic, bounded, input-checksum-seeded sample (the endpoints of both axes, a spread of physical write-unit and inner-chunk boundaries, a spread of Analyses and seeded cells). The build records `validation_mode`, the sample strategy, seed and cell count, and its duration, and an isolated unsampled corruption is caught by the exhaustive standalone audit instead. A release with no `indexed_subsets` group stays valid and unchanged, and a reader MUST refuse a subset whose recorded source release, store, format, assembly or encoding does not match the release, before decoding any value (ADR 0061, issue #264, #266);
- the recorded layout matches the arrays: the Dense planes' `chunk_shape` and `shard_shape` in `manifest.json` `provenance.dense`, in the `index.sqlite` `dense` blob (0.2 only) and in the `data.zarr` root attributes each clip to the plane's dimensions to equal the plane's actual **inner** chunk, and name its actual shard, and the three compressors agree. A manifest that describes one shape over arrays of another is a silent failure class (§10a);
- the per-variant chunking rule applies to the **inner** chunk of a sharded array, not to the shard (§6, §10a);
- the Store Release directory contains no top-level file or directory beyond what its `primary_layout` (and, for Hybrid, its nested Dense Component directory) legitimately produces per §1/§10/§11/§16/§17 — the envelope is closed, not merely a set of required entries (issue #80). From 0.3.0 that envelope also depends on the Completion State: an Observed-Only release, and a Hybrid's outer release, carries no `index.sqlite` (§1, ADR 0102).

**When a new rule that published Stores fail is an error, and when a warning.** A
new rule is an **error** when the class it finds is a wrong answer in published data:
a value, count or identity the release returns that does not say what it claims, so a
reader acting on it is misled. Such a rule fails a published Store until it is
rebuilt, which is the point: the Store is wrong. #362's `completion.imputed_total` and
`completion.missing_total` are errors on every release (the owner's ruling), and
#410's `variant_table.assembly_gap` and #510's `associations.z_plausible` follow from
it; those two are gated on the format, an error from 0.2.2 and a warning before, as
`SeverityByFormat` and `FoldByFormat` gate, because no builder of an earlier format
could avoid the class and nothing rewrites such a release (#367). A new rule is a
**warning** when the class is one of provenance or shape that leaves every answer the
release returns right, and `format_version` did not move, so a release built before
the rule cannot be told by its stamp from one built after: #257's
`hybrid.overflow_associated` (an off-panel variant that holds no association) and
#327's `completion.ld_panel_unrecorded` (a completion that does not record the panel
it read). This records the rule the severities above follow; it changes none of them.

### 20.0 Validation Rules

Every check above is a named **Validation Rule** (ADR 0074). A rule judges one kind of
target:
- *release*: a Store Release, a Hybrid's outer release, or its nested Dense Component;
- *grid*: a Dense grid, a Dense Component's included;
- *sequence*: a Ragged release's association sequence, or a Hybrid's Ragged Overflow.

From format 0.3.0 a Hybrid's Dense Component carries no Variant Table and no
`analyses.tsv` (§16, #472). The `variant_table.*` rules and `sqlite.variant_aliases` do
not judge it; the rules that read its variants read the shared axis in its panel rows,
and its `envelope.required` names the shared search indexes it reads. The
`analyses.*` table rules judge the Hybrid's own `analyses.tsv`, its one copy of the
Analyses, as before 0.3.0 they judged the Dense Component's copy; and
`analyses.se_out_of_range_partition` has no component count to compare.

A rule may run after others. It is skipped, and recorded as skipped with the rules
that blocked it, when one of those failed or was skipped on its target or a target it
belongs to. A skip is not a pass. Whether a rule applies to a target is asked only
after its prerequisites passed. `fidelity.source`, which runs after every error rule
before it, is stopped only by one that failed. A *fold* is judged from one streamed read of its
target that every fold on it shares; a *check* reads what it needs. A fold may run after an
earlier fold on the same read: that prerequisite is decided when the read ends, the
folds are judged in this table's order, and whether the later fold applies is asked
before the read. A check may take part of what it reads from that streamed read instead
of reading it again (`encoding.eaf` the EAF exception table, `subsets.indexed` the
planes). `encoding.eaf` reports exactly what it would have reported reading the table
for itself. `subsets.indexed` takes the planes as one 64-bit digest per comparison unit,
under a key drawn at random once per run, and compares a unit cell by cell where the
digests disagree: a change to one value of one cell is always found, and a corruption
of several cells or planes in one unit is missed with probability about 2^-64 per unit,
whatever the key; no finding depends on the key. One listed
before the read's first fold is then decided when the read ends, and every rule that
runs after it is judged as if it had been decided first.

A Dense grid's read may be spread across forked workers (`validate --n-workers`, §20.1,
issue #315). Each band is measured wherever it is read and added in band order: every
fold's total, the first failure on the read, a plane reported undecodable, and each
riding check's share are the ones one process reaching the bands in order reaches, so
the report is the same at any worker count. The EAF exception table is still read once
a pass, by the process driving it, and the digest key is drawn there once and shared
with every worker. An association sequence's windows, each with the cell before it, its
variant-centric index's windows, and a 0.4.0 Store Variant Table's blocks of rows, each with
the row before it, are spread and added the same way (issue #599); the table is read once,
in order, by the process driving the pass, and each plane of the index once, a window at a
time, on the workers. Every other check of the Store Variant Table, and every check of `analyses.tsv`
and the envelope, runs in one process.

**A release converted by `ogdb rewrite-release --convert-legacy`** (§21.4) records the
rules it does not meet in `provenance.converted_from.deviations`. Only four may be listed
-- `variant_table.indel_order`, `variant_table.source_alid`,
`side_tables.se_exceptions_rounded` and `variant_table.lifted_contig` -- each for the reason
`manifest.converted_from` checks. `variant_table.lifted_contig` covers only the rows the rule
cannot judge for want of a `source_alid`: a lifted release's rows on an alt, random or
unplaced contig, counted in `lifted_contig_unjudged` (#504, ADR 0105, 26 Nov 2026). Where the
count is the rule's own, its "not judged" warning names the conversion. Where it is not, the
rule fails. A row it judges lifted onto such a contig is never lowered.
Each listed so reports what it judges an error as a **warning** that names the conversion
and says a rebuild from source fixes it; any other entry is not lowered and fails
`manifest.converted_from`; every other rule is unchanged, a rule that could not read
what it judges still fails, and nothing is skipped. A rebuild writes no `converted_from`.

`validate_store(path, rules={...})` runs the named rules and the rules they run after,
and refuses a name this table does not list. `ValidationResult.failed()` names the
rules that reported an error. `validate --format json` reports each finding's rule,
severity and target beside its message, skips included (§20.1). The names are
stable: a rule is renamed or removed only by a
change to this table, which the test suite holds to the registry, in its order.

| Rule | Judges | Kind | What it checks |
|---|---|---|---|
| `manifest.loads` | release | check | `manifest.json` loads, in a format this build reads; nothing else runs without it |
| `zarr.format` | release | check | the Zarr tree is in the on-disk format `format_version` names |
| `envelope.required` | release | check | every entry the layout requires is present |
| `envelope.closed` | release | check | no entry the layout does not produce is present |
| `manifest.coverage` | release | check | the declared association coverage is one the layout can carry |
| `manifest.format_stamp` | release | check | a 0.2 release is stamped the lowest `format_version` its features use: 0.2.2 when its indels are spelt reference first, whether or not it declares `regions.tsv`; otherwise 0.2.1 when it declares `regions.tsv`, 0.2.0 when it does not (§21.3); a release newer than 0.2.2 is not judged, and the rule warns that the package must be upgraded (§21.2); a release stamped 0.4.0 fails without `cpra_normal_form`, and one of an earlier stamp fails with it (§2, §21.3); a 0.3-series Hybrid root is stamped 0.3.1 exactly where it declares a collision record (§2c), and a nested Dense Component or any other release refuses that entry and its files |
| `manifest.cpra_normal_form` | release | check | the manifest's `cpra_normal_form` (§2) is present, holds exactly `alleles` `ref_alt`, `signed_for` `alt` and `indels` `left_aligned`, and `sequence` with `assembly` equal to `reference_assembly` and `digest` 64 lower-case hex characters; a Hybrid's root and Dense Component declare equal values. After `manifest.format_stamp` |
| `manifest.reference_sequence` | release | check | `provenance.reference_sequence` (§2) holds exactly §2's seven keys, each of §2's JSON type; its `assembly` and `digest` equal `cpra_normal_form.sequence`'s; its `sha256` is 64 lower-case hex characters; its `format` and `format_version` name a Byte Genome format ogquery reads. a Hybrid's root and Dense Component declare equal values (§2). After `manifest.cpra_normal_form` |
| `manifest.cpra_admission` | release | check | `provenance.admission` (§2) is present, an object holding `rules` and `dropped` alone. `rules` is a string naming a rule set the validator implements, `admission/17` or later: a rule set before `admission/17` fails the rule, and so does one the validator does not know, since it cannot say which reasons that set holds; either failure names the rule set. `dropped` is an object with exactly one key for each reason of that rule set, the five §4.0 adds among them, and no other key, each value a JSON integer of at least `0`; a failure names each missing, extra or ill-typed key. `admission/18` holds `lift_rsid_disagrees` (#543) and `admission/17` does not, so an `admission/18` declaration without it, written before #543, fails. a Hybrid's root and Dense Component declare equal values (§2). After `manifest.cpra_normal_form` |
| `manifest.lift_reference_changed` | release | check | `provenance.admission.rules` names `admission/18` or later. A 0.4.0 release whose rules are `admission/17` was built before lifted SNVs whose GRCh38 REF is the source's other allele were kept (§4.0, #540): it dropped each one as `lift_reference_mismatch`, 25,067 rows over OGS-00009's two UK Biobank Analyses, so it fails, naming the rule set, and is rebuilt; it also dropped every GWAS-SSF row whose `hm_code` is 14, 15 or 16, which `admission/18` keeps where its raw position checks out against dbSNP (§4.0, #542), and the finding says so. It reads the rule set itself, after `manifest.cpra_normal_form` alone, so a fault elsewhere in `provenance.admission` (which `manifest.cpra_admission` reports beside it) hides no rebuild finding; a rule set before `admission/17`, or one the validator does not know, is `manifest.cpra_admission`'s finding alone |
| `manifest.cpra_admission_membership` | release | check | A CPRA Hybrid's shared Admission counts file and both manifest digests agree. The file has each current Analysis once and its rule set and count sums agree with the manifests (§2), judged against the rule set the manifests record, so a consistent `admission/17` Hybrid passes here and is `manifest.lift_reference_changed`'s finding (#540). Earlier Hybrids may omit the file and both declarations. |
| `manifest.dbsnp` | release | check | `provenance.dbsnp` (§4.0) passes the Store Reader's declaration check. It holds exactly its seven keys with their required JSON types, non-negative file sizes and counts, and checksums of 32 (`md5`) and 64 (`sha256`) lower-case hex characters. The table declares `opengwasdb-dbsnp-rsids` format version `1` or `2` as a JSON integer, and `table.sequence_digest` equals `cpra_normal_form.sequence.digest`. Under version `1` the counts of named, absent and disputed variants sum to the release's variant count; under version `2` named and absent do, and disputed (named by the lowest of several rsids) is at most named. Where the sidecar lengths are readable, `named` equals `variant_rsid_index.npy`'s length and `aliases` equals `variant_rsid_alias_merged.npy`'s. On a Hybrid's Dense Component the entry's absence passes, and carrying it fails the rule. After `manifest.reference_sequence`, which judges the sequence its `table.sequence_digest` is compared with |
| `manifest.converted_from` | release | check | a release converted by `--convert-legacy` (§21.4) lists in `provenance.converted_from.deviations` only rules a conversion records, each for the reason its record gives: `variant_table.indel_order` from a `source_format_version` before `0.2.2`, `variant_table.source_alid` where `lifted` is true, `side_tables.se_exceptions_rounded` with its counts `se_exceptions_rounded` and `se_exceptions`, `variant_table.lifted_contig` where `lifted` is true, `variant_table.source_alid` is listed and `lifted_contig_unjudged` is a positive count; any other entry fails, and is not lowered |
| `manifest.lineage` | release | check | a spliced release's last `provenance.lineage` entry (§2b) records every key §2b names but the optional `se_fit`, `completion_reference_n` and `proof`, its counts as integers and its `added` and `dropped` as lists of `analysis_id` strings (a malformed one is a finding that names it); its `n_analyses_after` equals the row count of `analyses.tsv`, and `n_analyses_before` less the number of `dropped` ids plus the number of `added` ones; every `added` id is a row, and no `dropped` id that is not also `added` is (ADR 0112 §9, #521) |
| `sqlite.analyses_table` | release | check | `index.sqlite` holds no `analyses` table; not judged on a release that carries no `index.sqlite` |
| `sqlite.provenance_only` | release | check | from format 0.3.0, `index.sqlite` holds no table but `completion_quality`: no `metadata`, no `variant_aliases` (ADR 0102) |
| `variant_table.rows` | release | fold | the Store Variant Table has as many rows as the release counts variants: the rows of the ALID sidecar from format 0.3.0, the entries of `variant_offsets.npy` on an earlier release (#469) |
| `variant_table.alid_index` | release | fold | the 0.2 series' fixed-width ALID search index covers exactly the indexable ALIDs, collision-free; not judged on a 0.3.0 release, which carries the sidecar instead |
| `variant_table.alid_sidecar` | release | fold | from format 0.3.0, the ALID sidecar names each row by the ALID the table gives it, its offsets start at 0, rise with every row and end at its byte array's end, its order names every row once, each key is the first 24 bytes of its row's ALID, and the keys run in the strict order of the full ALID bytes (§4, ADR 0105); not judged on an earlier release, or on 0.4.0, whose `variant_table.cpra_sidecar` stands in its place |
| `variant_table.cpra_sidecar` | release | fold | the CPRA sidecar (§4.0) names each row by the CPRA the table gives it, its offsets start at 0, rise with every row and end at its byte array's end, its order names every row once, each key is the first 24 bytes of its row's CPRA, and the keys run in the strict order of the full CPRA bytes; each row's `chromosome`, `position`, `ref` and `alt` are its CPRA's four fields. In place of `variant_table.alid_sidecar`, which is not judged on 0.4.0 |
| `variant_table.position_sidecar` | release | fold | from format 0.3.0, the position sidecar places each row at the chromosome and position the table gives it; each array has its dtype; its chromosome offsets start at 0, rise with every chromosome and end at the row count; each chromosome is named once, in the canonical chromosome order; and every position is at least 1 and never falls within a chromosome (§4, ADR 0105 §6); not judged on an earlier release |
| `variant_table.source_alid_sidecar` | release | fold | from format 0.3.0, the `source_alid` sidecar gives each row the state the table's `source_alid` and ALID give it (0 for a blank, `.`; 1 for its own ALID; 2 for another), and each state-2 row the table's text; each array is 1-d of its dtype, every state is 0, 1 or 2, the offsets number the state-2 rows plus one and rise with each, so text is held for those rows alone, and it holds one row per row of the table (§4, #470); a missing file fails `envelope.required`; not judged on an earlier release, or on 0.4.0, whose `variant_table.source_cpra_sidecar` stands in its place |
| `variant_table.source_cpra_sidecar` | release | fold | the `source_cpra` sidecar (§4.0) gives each row the state the table's `source_cpra` and CPRA give it (0 for `.`, 1 for its own CPRA, 2 for another) and each state-2 row the table's text, under 0.3.0's `variant_table.source_alid_sidecar` structure checks. In place of that rule, which is not judged on 0.4.0 |
| `variant_table.rsid_index` | release | fold | every rsid in the table resolves through the rsid search index; not judged on 0.4.0, whose `variant_table.rsid_integer_index` stands in its place |
| `variant_table.rsid_rows` | release | fold | from format 0.3.0, the rsID index, inverted, names each row by the rsID the table gives it, and a row the table gives none by none, so `variants_table()` and resolved rows, which read the index, give the table's rsIDs (§4, #469); an rsID wider than the index's 24-byte slot fails it; not judged on an earlier release, or on 0.4.0, whose `variant_table.rsid_integer_index` stands in its place |
| `variant_table.rsid_integer_index` | release | fold | **the index is sorted and complete** (§4.0): both files present, one-dimensional, `<u4` and `<i4`, of one length; the rs numbers non-decreasing, each at least 1, and the rows strictly rising within one rs number; every row a Variant Index of the release, none twice; and the index, inverted, names each row by the rsid the Variant Table gives it (`rsN`) and a row the table gives none (`.`) by none. A failure names the first entry or row out of place. In place of `variant_table.rsid_index` and `variant_table.rsid_rows`, which are not judged on 0.4.0 |
| `variant_table.rsid_alias_index` | release | fold | both files present, one-dimensional, `<u4`, of one length; the merged rs numbers strictly rising, and every merged and current rs number at least 1, since rs0 is no rsid and §4.0's query spells none; **every alias's current rsid is in the Store**: each current rs number is in `variant_rsid_index.npy`, so an alias always finds a row; and no merged rs number is in it, so a name is never also an alias. A failure names the pair |
| `variant_table.sequence` | release | fold | rows are in `variant_index` order, one per canonical variant |
| `variant_table.representatives` | release | fold | the tabix index finds the rows the table holds, and on a release before 0.3.0 so does the offset sidecar; on 0.3.0, where no query reads the table or its tabix index, the tabix index is still checked as the convenience it is (§1.1), and the position sidecar, not offsets, places the rows (#469) |
| `variant_table.indel_order` | release | fold | from format 0.2.2, every indel row's ALID spells its alleles as the row records them: its `effect_allele` then its `other_allele`, and, for a lifted variant, its reference first as its `source_alid` does; not judged on a 0.2.1, 0.2.0 or 0.1.0 release, which sorts an indel's alleles, or on 0.4.0, whose `variant_table.cpra_shape` stands in its place |
| `variant_table.cpra_shape` | release | fold | every row's CPRA is well-formed and normal by shape (§4.0): a primary contig's canonical label, a position of at least 1, REF and ALT non-empty, A/C/G/T only and different, and `trim_alleles` leaves it unchanged; a failure names the row, its CPRA and its trimmed form. Reference-free. Witnesses `contig_not_primary`. In place of `variant_table.indel_order`, which is not judged on 0.4.0 |
| `variant_table.cpra_unique` | release | fold | no two rows hold one CPRA; a failure names the CPRA and both rows, since a lookup by it would answer one and hide the other |
| `variant_table.lifted_contig` | release | fold | no row on an alt, random or unplaced contig has a `source_alid` on another contig: a lift left no variant there (§4); an error from format 0.2.2, a warning on an earlier release, 0.9.0's 0.2.1 included, which #367 owns; a row with no `source_alid` is not judged, and warned of as such: on a release converted `--lifted` that records them as its `variant_table.lifted_contig` deviation, the warning names the conversion, and a recorded count other than the rule's fails it (#504) |
| `variant_table.assembly_gap` | release | fold | on a GRCh38 release, no row is in an assembly gap, a run of two or more `N`, or past its contig's end (§4, #410): a build drops such a row as `in_assembly_gap` or `past_contig_end`; an error from format 0.2.2, a warning on an earlier release, as `variant_table.lifted_contig` is; a single `N` base is not a gap; a release on another readable assembly is not judged, and one whose `reference_assembly` names no assembly is skipped, saying so |
| `variant_table.source_alid` | release | fold | a release whose manifest records a lift (a `provenance.lift` block with `n_lifted` above 0, or a `provenance.chain_file`, which a build writes as a default label whether or not it lifted) has at least one row with a `source_alid`; one blank row is no fault (a collision, or a row Reference Completion added from the panel), but a table with none holds no row's lift provenance (#449); a release in which every row is ambiguous under #85 (its sites name different origins) also fails, which only a toy fixture can be; an error on every `format_version`, a 0.2 release included -- every hosted release is rebuilt from source at 0.3.0; the rows are counted from the `source_alid` sidecar from 0.3.0, which `variant_table.source_alid_sidecar` holds to the table, and from the table before it; a Hybrid is judged on its shared table alone; not judged on 0.4.0, whose `variant_table.source_cpra` stands in its place |
| `variant_table.source_cpra` | release | fold | a release whose manifest records a lift has at least one row with a `source_cpra`, as `variant_table.source_alid` requires of 0.3.0; and a release whose manifest records no lift has no state-2 row, since a GRCh38 source's row names its own CPRA (§4.0). In place of `variant_table.source_alid` |
| `variant_table.ref_alt` | release | check | runs only when `validate --byte-genome PATH` names a Byte Genome whose computed sequence digest is the release's `cpra_normal_form.sequence.digest`; one with another digest fails the rule, naming both; without one it is recorded as not run, which is not a pass. For a sample of rows drawn with the run's fidelity seed (`validate --fidelity-seed`; every row of a release of up to 1,000,000, else 1,000,000), each row's REF is the bases the sequence carries at its position. Witnesses `ref_mismatch`, `allele_not_reference`, `indel_reference_mismatch` and `lift_reference_mismatch` |
| `variant_table.indel_left_aligned` | release | check | runs exactly when `variant_table.ref_alt` runs, after it. For a sample of indel rows drawn with the same seed (every indel row of a release of up to 100,000, else 100,000), `normalise_indel` returns each row's CPRA unchanged: no indel can shift further left |
| `variant_table.rsid_dbsnp` | release | check | runs only when `validate --dbsnp PATH` names a derived table whose `vcf` and `merged` SHA-256s, sequence digest and format version are `provenance.dbsnp`'s; another table fails the rule, naming both; without one it is recorded as not run, which is not a pass. For a sample of rows drawn with the run's fidelity seed (every row of a release of up to 1,000,000, else 1,000,000), each row's rsid is the table's for its CPRA (a disputed CPRA's lowest), and none where the table holds none; and the alias index is exactly the table's pairs whose current rsid is in the rsid index. Witnesses a name that is not dbSNP's |
| `variant_table.collisions_recorded` | release | check | where `provenance.build_inputs.source_alid_collisions` is recorded (or a record file is held), the entry is counts and its files agree with it: `<u4`, strictly ascending rows of the axis, each collided row one the `source_alid` sidecar names none for; the known-rows file exactly where `kept_unknown`; read a bounded chunk of rows at a time (§2c) |
| `sqlite.variant_aliases` | release | check | every alias names a variant the table holds; skipped where there is no alias table; not judged on a 0.3.0 release, which carries none |
| `analyses.readable` | release | check | `analyses.tsv` parses |
| `analyses.retired_columns` | release | check | no retired column is present |
| `analyses.analysis_index` | release | check | one row per `analysis_index`, covering exactly `0..n-1` |
| `analyses.analysis_id` | release | check | no `analysis_id` names two rows |
| `analyses.completion_declared` | release | check | every `completion_n_imputed_total` is an integer, and an Analysis completed against no ancestry declares no imputed cells |
| `analyses.vocabularies` | release | check | each controlled column holds only its vocabulary's values |
| `analyses.original_sd_recorded` | release | check | an Analysis whose `original_sd_method` rescales records a finite, positive `original_sd`, at every `format_version` (§7a) |
| `analyses.sd_scale_standardised` | release | check | an Analysis with `stored_effect_scale=sd` has a rescaling `original_sd_method` or `declared_standardised`, at every `format_version` (§7) |
| `analyses.effect_labels` | release | check | an Analysis's effect labels agree with each other and its scale: `source_units` names its `effect_unit` and has `original_sd_method=unavailable`, no other scale names a unit, an `interaction` names its exposure, and no other type but `main_effect_in_interaction_model` names one (§7b, ADR 0128) |
| `analyses.eaf_source` | release | check | an Analysis with `eaf_source=reference_panel` records no `eaf_orientation=passed`, no `ancestry_assignment_method=af_assigned` and no `original_sd_method=estimated_from_source_maf`: each would treat the LD panel's frequencies as the study's (§7a, §9.1, ADR 0123) |
| `analyses.top_hit_count_columns` | release | check | the Top-Hit Count columns are present and non-negative integers |
| `analyses.top_hit_counts` | release | check | each Analysis's `n_hits_5e8`, `n_hits_5e6` and `n_hits_5e4` equals the rows its tier holds for it (by `analysis_index`), in every `analyses.tsv` the release carries: a Dense or Ragged release's own tiers, a Hybrid root's both components', a Dense Component that carries its own table (before 0.3.0) its own; a counted component without a Top-Hit Index, or a row whose `analysis_index` names no Analysis, fails it; an error from `format_version` 0.2.2, a warning before it (#509, ADR 0107). Catches the counts `complete-hybrid` left stale after its crossover fold (OGS-00011) |
| `analyses.se_out_of_range_count` | release | check | `n_missing_se_out_of_range` holds a non-negative integer on every row from `format_version` 0.2.3, a Hybrid root's included; below it, blank (unknown) or a non-negative integer (§7a) |
| `analyses.se_out_of_range_partition` | release | check | a Hybrid root's `n_missing_se_out_of_range` is at least its Dense Component's, Analysis by Analysis (§7a); from 0.3.0 the component counts none of its own, so nothing is compared (§16) |
| `regions.table` | release | check | `regions.tsv`, when present or declared, is declared by the manifest's `regions` entry, has its SHA-256, parses as a region table and names only Analyses the release holds (§2, §17) |
| `effect_consistency.evidence` | release | check | on a release with the effect-consistency columns: all five are present, and every Analysis carries an outcome (a blank is a build since #510 that stamped none); each outcome says what the build measured: `refused` fails (the Analysis's stored z contradicts its source's p-value); `passed` carries both medians and a positive row count and no reason; `skipped` names a skip reason and no measurement (§9.2, #510). A release with none of the columns is not judged |
| `effect_consistency.hits_disagreement` | release | check, warning | an Analysis whose exact scan counts meet §9.2's significant-variant disagreement rule; the finding names the Analysis, both hit counts, both far counts and the rows scanned. It does not change the `effect_consistency` outcome (stores #643, ADR 0124) |
| `effect_consistency.unchecked` | release | check, warning | a release whose `analyses.tsv` has none of the effect-consistency columns was built before #510: nothing in it says its Analyses' effects are on the scale they claim (§9.2) |
| `csr.arrays` | sequence | check | `offsets`, `variant_index`, `z` and `se` are present |
| `csr.lengths` | sequence | check | each parallel array, `eaf` included, holds one entry per association |
| `csr.analyses` | sequence | check | `analyses.tsv` has one row per segment `offsets` bounds |
| `csr.observed_only` | sequence | check | an Overflow holds no imputed array |
| `hybrid.dense_to_shared` | release | check | `dense_to_shared` against the shared variant axis: it names only rows of the shared variant table, in strictly ascending order, so no row twice; each fault is reported by itself (§16) |
| `hybrid.component` | release | check | the Dense Component opens as a Dense release. In 0.4.0 its own dbSNP declaration or rsid sidecars prevent it from opening. Faults in the shared rsid files or their root declaration are judged by the root's rules |
| `hybrid.component_format` | release | check | a 0.3.0 or 0.3.1 Hybrid root has a 0.3.0 Dense Component, and a 0.4.0 root a 0.4.0 one (§16) |
| `hybrid.plan` | release | check | both components declare one statistic encoding; of the N, the Dense Component declares `n_grid` and no `n`, the root `n` and no `n_grid`, both or neither (§6a) |
| `hybrid.coverage` | release | check | `dense_to_shared` against the Dense side: it names one shared row for each Dense Component row, and each Dense row's shared row holds its variant. From format 0.3.0 the Dense side is only the panel, the rows of its grid, as the component carries no variant of its own (§16, #472); before it, the component's Variant Table, whose representative rows' ALIDs are compared |
| `encoding.dtypes` | grid, sequence | check | each plane has the dtype its declared encoding stores |
| `encoding.per_variant_chunks` | grid, sequence | check | no per-variant array is chunked as one block |
| `encoding.eaf` | grid, sequence | check | the `eaf` plane, baseline, exception table and reference match the plan |
| `encoding.n` | grid, sequence | check | the Ragged `n` plane is present exactly when declared, in its dtype, beside any `se` plan; a grid declares none, as its `n` array is `encoding.n_grid`'s (§6a), and holds no `n` array that neither declares; a sequence declares no `encoding.n_grid` |
| `encoding.se` | grid, sequence | check | the `se` plane's coefficients and exception table match the plan |
| `encoding.z` | grid, sequence | check | the `z` plane's overflow table matches the plan |
| `sample_size.length` | sequence | check | the `n` plane holds one code per association |
| `dense_sample_size.declaration` | grid | check | a Dense `n` grid `encoding.n_grid` declares is present, in a 0.4.0 release, `uint32` with the missing code as its fill value, `n_variants` rows by one column per Analysis the declaration names, each an Analysis of the component (§6a, ADR 0117) |
| `dense_sample_size.scope` | grid | check | in a 0.4.0 release, every Analysis `encoding.n_grid` gives a column declares `sample_size_scope=variant_level`, and every `variant_level` Analysis has a column (§8) |
| `by_variant.present` | sequence | check | the variant-centric index is present in the 0.2 series; skipped in 0.1.0 without one |
| `by_variant.provenance` | sequence | check | the manifest records the index, and describes the index present |
| `by_variant.offsets` | sequence | check | the index's runs span `[0, N)` over the variant axis, and each column is `N` long |
| `by_variant.members` | sequence | check | `eaf`, `imputed` and `n` are on both sides or neither |
| `by_variant.layout` | sequence | check | each index array has its role's inner chunk and shard |
| `by_variant.analyses` | sequence | fold | every index row names one of the component's Analyses |
| `by_variant.order` | sequence | fold | within each variant's run, the rows' Analyses are non-decreasing |
| `grid.planes` | grid | check | `z` and `se` are present, and every plane spans the grid's axes |
| `grid.eaf_side_lengths` | grid | check | the per-variant `eaf` side arrays are the variant axis's length |
| `completion.mask` | grid, sequence | check | a completed component carries a mask of its shape, and a grid binary panel flags |
| `completion.one_mask` | grid, sequence | check | a component carries one imputed mask, `imputed` or `r2_pred`, never both (§15.1) |
| `completion.r2_pred_dtype` | grid, sequence | check | an `r2_pred` plane is `uint8` (§15.1) |
| `completion.score_required` | grid, sequence | check | a 0.4.0 completed component carries no `imputed` mask (§15.1): every layout, a Hybrid's Dense Component as a Dense release. A Hybrid's Overflow is no completed component: it holds no mask of either kind, which `csr.observed_only` holds. Through `validate`, the pinned reader refuses a Dense Component carrying `imputed`, and an Overflow carrying either mask, at opening, reported as `manifest.loads`; these rules are the backstop for a reader that opens it |
| `completion.ld_panel` | release | check | a completion that records any of the LD panel fields added at #327 (§12.1) records all five, the digest is a sha256, a `digest`-sourced `ld_panel_id` is the digest's `sha256:` prefix, and a Hybrid's root and Dense Component record the same panel; an error |
| `completion.ld_panel_genome` | release | check | a completion that records a CPRA-native panel (§13.3: any of `ld_panel_format`, `ld_panel_sequence_digest`, `ld_panel_sources`, or `panel_indels.reference_from` `cpra`) records its five #327 fields and all three, each source with its `kind`, `id`, `location`, `n_blocks` and a SHA-256 `digest`, and its `ld_panel_sequence_digest` is the release's own `cpra_normal_form.sequence.digest`; an error |
| `completion.not_imputed` | release | check | routing (§12, #579): every Analysis the ancestry filter admits (ADR 0028) and the release leaves uncompleted, `completed_against` blank, is named in `provenance.completion.not_imputed`, whether or not it has cells to miss; the Dense Component's record is the root's, list for list; a record that is malformed (not a list of `{analysis_id, reason}`, an id named twice, a blank reason), names an Analysis the release does not hold, or names one whose `completed_against` is not blank fails |
| `completion.ld_panel_unrecorded` | release | check, warning | a completion records the LD panel fields added at #327; a **warning**, since an earlier completion records only `ld_panel_id` (the one name every completion carried) and its `format_version` is unchanged |
| `se_exact.increment_only` | grid, sequence | check | `se_exact` appears only in an Increment, a release recording `provenance.increment_of` (§2c) |
| `se_exact.shape` | grid, sequence | check | `se_exact` has `se`'s shape; a mismatch is reported, and the `se_exact` folds do not run (§2c) |
| `se_exact.dtype` | grid, sequence | check | `se_exact` is `float32` (§2c) |
| `se_exact.se_plane` | grid, sequence | check | `se_exact` sits beside a `float16` `se` plane only, read from the declared plan (§2c) |
| `csr.segment_order` | sequence | fold | `variant_index` strictly increases within every Analysis's segment |
| `csr.shared_rows` | sequence | fold | an Overflow's `variant_index` addresses rows of the shared variant table |
| `hybrid.partition` | sequence | fold | no Overflow association is at a Dense Component variant |
| `by_variant.counts` | sequence | fold | each variant holds as many index rows as the sequence holds cells |
| `by_variant.planes` | sequence | fold | every index row holds the `n` and mask (`imputed` or `r2_pred`) codes its association holds in the sequence, each plane both hold: an order-independent digest of each association's (Analysis, variant, code), folded over the sequence's one read and compared with the index's, read a window at a time; names the plane that differs. Every row, where `by_variant.sample` reads a sample |
| `hybrid.overflow_associated` | sequence | check, warning | every shared row off the Dense Component holds a Ragged Overflow association: a Hybrid release's Ragged Overflow holds only variants with a stored association (§4, #257). Read from the variant-centric index's runs, after `by_variant.counts` holds them to the sequence; names the count and the first such shared row. A **warning**, since `format_version` did not move with #257 and a two-pass release built before it may hold such variants, with their rsids and no association |
| `associations.decodable` | grid, sequence | fold | every block's SE decodes under the declared plan |
| `associations.se_infinite` | grid, sequence | fold, warning | names the cells of a `float16` `se` plane holding `+inf`, in a release before `format_version` 0.2.3 |
| `associations.se_out_of_range` | grid, sequence | fold | from `format_version` 0.2.3, no decoded `se` is above 65,504, `+inf` included (§15) |
| `associations.se_negative` | grid, sequence | fold | no finite SE is negative |
| `associations.markers_paired` | grid, sequence | fold | Z and SE are missing in exactly the same cells |
| `associations.markers_canonical` | grid, sequence | fold | every missing marker is the canonical one |
| `completion.mask_binary` | grid, sequence | fold | the imputed mask holds only 0 and 1 (0.3 series and earlier; a 0.4.0 `r2_pred` is judged by §15.1) |
| `completion.r2_pred_code_zero` | grid, sequence | fold | no `r2_pred` code is 0: a fill whose code is 0 is dropped, never stored (§15.1) |
| `completion.imputed_present` | grid, sequence | fold | an imputed cell carries both Z and SE |
| `completion.r2_pred_present` | grid, sequence | fold | a cell whose `r2_pred` code is not 255 carries both Z and SE (§15.1) |
| `completion.off_panel` | grid | fold | no off-panel row is imputed |
| `completion.declaration` | grid, sequence | fold | each Analysis holds imputed cells exactly when it declares them |
| `completion.imputed_total` | grid, sequence | fold | each Analysis's `completion_n_imputed_total` is exactly the cells its imputed mask marks (§12); a cell two blocks fill is one, and one they disagree on is none; every `analyses.tsv` that declares it is judged (a 0.2.3 Hybrid's root as well as its Dense Component's), and a value that is not a non-negative integer fails |
| `completion.recorded_total` | grid, sequence | fold | an error from 0.4.0, a warning before it: when `records/complete.json` sits beside the Store, every imputed total it states is the cells the imputed mask marks (#545). The totals it states are the CLI's JSON summary `n_imputed` and the two legacy Dense lines (`Completion done: N imputed,` and `Reference completion complete: … (N imputed,`), read line by line and nothing else; a Dense pass's total counts cells an Overflow fold then replaces, so `complete-hybrid` states only the post-fold total (`CompletionOptions.report_totals`). A record with an empty stdout, no summary, or an `n_imputed` that is not a count is reported; no record beside the Store is a Skip, not a pass, and so is one beside a release whose `provenance.lineage` has an entry that added or dropped Analyses: the record is of the completion of the release that was spliced (#508), and `completion.imputed_total` still judges each Analysis |
| `completion.missing_total` | grid, sequence | fold | each Analysis's `completion_n_missing_total` against the cells the release holds no value at (§12): a Dense release's off-panel missing cells exactly, a Ragged release's missing rows as an upper bound; unreadable values fail, in every `analyses.tsv` that declares it |
| `completion.below_floor` | grid, sequence | fold | on a 0.4.0 completed component, no imputed cell's stored frequency, the panel's, has a MAF below its Analysis's `completion_observed_maf_floor` by the kernel's own gate (`below_floor`, §12.2); an Analysis with imputed cells and a blank floor fails, as does an `analyses.tsv` without the column or with a floor that is not a frequency in `[0, 0.5]` |
| `completion.imputed_eaf` | grid, sequence | fold | on a 0.4.0 completed component, every imputed cell stores a frequency (the panel's, §12.2): one storing none cannot be judged against a floor, and fails |
| `completion.failed_total` | grid | fold | on a 0.4.0 completed Dense component, `provenance.completion.n_missing_imputation_failed` is the on-panel missing cells less the targets skipped below a floor (the `completion_n_below_floor_total` sum), less at most the cells left out for their SE (`se_out_of_range`): a record that counts a skip as a failure fails (§12.2) |
| `completion.quality_counts` | grid, sequence | fold | for Analyses with at most one quality row (its block's attempts, §12): a Dense row's `n_imputed + n_missing + n_below_floor` equal the stored imputed and on-panel missing cells, each count apart; a Hybrid Dense Component's equal them plus the attempts its crossover overwrote (`crossover_overwritten`); a Ragged row's imputed count is at least the imputed rows held and at most those plus the missing rows held, its imputed plus missing equal the rows held less at most its `n_below_floor` (a missing row the source stored at a skipped target, carried); ancestry exclusion qualifies missing-cell comparison, as does a recorded `completion.not_imputed` naming an Analysis with blank `completed_against` (the record itself is `completion.not_imputed`'s, #579) |
| `associations.eaf_range` | grid, sequence | fold | no decoded frequency falls outside `[0, 1]`; skipped on a component holding none, and behind `side_tables.eaf_exceptions` where the plane cannot be decoded |
| `analyses.observed_maf_floor` | grid, sequence | fold | where `analyses.tsv` records `observed_maf_floor` (a 0.4.0 Observed-Only release built since #568, §7a), each Analysis's is exactly the smallest MAF of its stored observed associations with a usable frequency, a Hybrid's over both its components, judged once the second component's pass ends; blank only where it stores none; a value that is no MAF fails. A completion reads the recorded floor and does not check it (§12.2), so on a completed 0.4.0 release recording `completion_observed_maf_floor` each completed Analysis's is held to the smallest MAF of its observed associations in the release: exactly, but for an Analysis a splice added (`provenance.lineage` `added`), whose each component's minimum may differ by that component's plan's decode error and the decoded frequency's `float32` rounding (§12.2). A completed release carrying `observed_maf_floor` fails (§7a) |
| `associations.z_plausible` | grid, sequence | fold | on a genome-wide release -- one whose manifest declares `association_coverage` `gwas`; a cis, cis-and-signals or signals-only release is not judged -- no Analysis with at least 1,000 observed associations has more than 30% of them at 5e-8 (\|z\| ≥ `z_critical(5e-8)`); imputed cells are not counted, and a Hybrid's Analysis is judged on its counts summed over the Dense Component and the Overflow, reported once, by the component whose pass ends second. An error from `format_version` 0.2.2, a warning before it. The measured gap: the twelve mis-scaled Analyses have 81% or more of their sources' rows at 5e-8, sound ones at most 9.7% (GCST90245992, height, OGS-00011); over every published Store only GCST002047 (OGS-00005) is flagged (`benchmarks/measure_z_plausibility.py`, `docs/benchmark-output/opengwasdb_510_z_plausibility.json`; §9.2, #510). A share above \|z\| 3 is not judged: it flags sound sources published only below a p threshold (GCST90444395, GCST90271757). Catches an odds ratio stored as a log-odds ratio and a mis-scaled effect in a Store built before builds checked effects |
| `associations.palindrome_strand` | grid, sequence | fold | no Analysis has more than 5% of its judged A/T and C/G SNVs on the other allele, and no variant is there in more than half of the 20 or more Analyses it is judged in, each component on its own. Judged are the observed ones in the stretches where GRCh38 runs against GRCh37, whose panel frequency (`eaf_reference`) is more than 0.15 from a half and whose own frequency is within 0.15 of it or of one minus it; the second is on the other allele. An Analysis with fewer than 20 is not judged, nor a component with no `eaf_reference`; a release with no such SNV to judge is skipped; one whose source gave no frequency passes, since its own is the panel's. A Hybrid's Analysis is judged on both components' counts. An error from `format_version` 0.2.2, a warning before it. An Analysis whose frequencies are a panel's (`eaf_source`) does not count towards a variant. Catches a source lifted without its strand, and a strand settled wrongly at one place in every source (ADR 0127, #367) |
| `associations.every_analysis` | grid, sequence | fold | on a genome-wide Dense or Hybrid release (`association_coverage` `gwas`), every Analysis has an observed association; imputed cells are not counted, and a Hybrid's Analysis is judged on its counts summed over the Dense Component and the Overflow, reported once, by the component whose pass ends second. A Ragged release is not judged. An error from `format_version` 0.2.2, a warning before it. Catches a study whose every row was dropped on the way in, which a query reads as no association (#613) |
| `side_tables.z_overflow` | grid, sequence | fold | the `z` overflow table describes exactly the overflow cells |
| `side_tables.eaf_exceptions` | grid, sequence | fold | the `eaf` exception table describes exactly the exception cells, and a plane that cannot be decoded is reported |
| `side_tables.eaf_baseline` | grid, sequence | fold | every cell holding a residual `eaf` code is at a variant with an `eaf_baseline`; without one its frequency is lost, and it would read as having none (§6a, ADR 0125 §8) |
| `side_tables.se_exceptions` | grid, sequence | fold | the `se` exception table describes exactly the exception cells |
| `side_tables.se_exceptions_rounded` | grid, sequence | check | no more than 1% of the `se` exception table is a value a `float16` plane stores, which is what a plane rounded before its plan was chosen holds; an error from `format_version` 0.2.2 and a warning before it, 0.9.0's 0.2.1 included |
| `se_exact.rounds_to_se` | grid, sequence | fold | where `se_exact` appears beside a `float16` `se`, each of its cells is `float16(se_exact)`, bit for bit, wherever `se_exact` is finite (§2c) |
| `se_exact.missingness` | grid, sequence | fold | where `se_exact` appears beside a `float16` `se`, the two hold an SE at exactly the same cells (§2c) |
| `se_exact.finite` | grid, sequence | fold | `se_exact` holds no `±inf` (§2c) |
| `sample_size.codes` | sequence | fold | every `n` code is a sample size or the missing code, and some cell of a Ragged release's plane holds a size (a Hybrid's Overflow may hold none, §6a) |
| `sample_size.scope` | sequence | fold | an Analysis holding per-association N declares `variant_level` scope |
| `sample_size.imputed_missing` | sequence | fold | every imputed row's `n` is the missing code: an imputed row holds no N of its own (§15.1) |
| `dense_sample_size.codes` | grid, sequence | fold | every code of the Dense `n` grid is a sample size or the missing code, a cell where its Analysis has no association holds the missing code, and every column holds a size, or in a Hybrid's Dense Component its Analysis's Overflow cells do (§6a, ADR 0117): the Overflow's counts come from the association scan's own pass over its plane, and a Hybrid's columns are judged when the second component's pass ends |
| `sample_size.largest_n` | grid, sequence | fold | each Analysis's largest stored N, over every component that keeps N (a Dense grid's column, a Ragged release's or a Hybrid's Overflow's `n` plane; a Hybrid's judged when the second component's pass ends), is at least 1% of its `sample_size`, where that is a positive number: a column under it is no sample size, which a build refuses (§8, #587) |
| `top_hits.arrays` | grid, sequence | check | every tier carries the arrays a tier of its format is made of (`abs_z` and `p_value` too before 0.3.0), and from 0.3.0 neither of those two |
| `top_hits.structure` | grid, sequence | check | every tier has parallel arrays, sound offsets and ordered slices |
| `top_hits.threshold` | grid, sequence | check | every tier row's \|z\|, recomputed from its `z`, clears the tier's threshold (`z_critical`); a NaN z does not |
| `top_hits.abs_z` | grid, sequence | check | before format 0.3.0, every tier's stored `abs_z` and `p_value` are what its `z` implies, recomputed through `store_reader.stats` (`abs_z` within 1e-3; `p_value` within 1e-3 relative, and absolutely only within float64's smallest normal number, where an `erfc` flushed a subnormal p to 0.0); not judged on 0.3.0, which stores neither |
| `top_hits.held` | sequence | fold | every tier cell is an association the sequence holds |
| `top_hits.z` | grid, sequence | fold | every tier cell's Z agrees with the decoded plane and clears the cutoff |
| `top_hits.se` | grid, sequence | fold | every tier cell's SE equals the decoded plane's |
| `top_hits.imputed` | grid, sequence | fold | every tier cell's imputed flag equals the mask's |
| `top_hits.eaf` | grid, sequence | fold | every tier cell's EAF equals the decoded plane's |
| `top_hits.complete` | grid, sequence | fold | a tier holds every cell whose \|z\| clears its cutoff |
| `clumps.declared` | release | check | the manifest declares `clumps` exactly when a 5e-8 tier holds `clumps/default/`, in each component of a Hybrid alike; `default` is the only configuration; the release is 0.3.0 or 0.3.1; `analyses.tsv` has `n_loci_5e8` and `n_unclumped_5e8` exactly when it declares `clumps`. Catches the group an interrupted step leaves undeclared, columns without the arrays they count, and Clumps on a release of a format no clumping step writes |
| `clumps.structure` | grid, sequence | check | `lead` is `int32` and `r` `int16`, each as long as the tier and its attribute's `tier_rows` (a rewritten tier takes `clumps/` with it, `write_index`; this rule catches arrays copied in beside a tier of another length); the `clumps` attribute holds every key §18.1 requires, `kb` 8000 (or 10000, written before opengwas/opengwasdb#566), the markers §18.1 lists, `unassigned_as` null or a key of `ld_stores`, and each `ld_stores` entry's `r2` equal to its `t_far` and its `reference_assembly` equal to the release's; `ld_stores_y` and `ld_stores_mt`, each where it is there, is an object, and each of its entries holds an `ld_stores` entry's identity keys, with `r2` equal to its `t_far`, the release's assembly, an `ld_stores` entry for its ancestry and that entry's `r_scale` (ADR 0109). Catches a dropped row, a tier rewritten under old arrays, a threshold, window or assembly other than the configuration's, and a Y or MT Store that could not have clumped its ancestry's Y or MT rows |
| `clumps.markers` | grid, sequence | check | within each clumped Analysis, −2 exactly on the tier's imputed rows; −3 exactly on the rows whose variant is an indel sharing its sorted spelling with another variant of the shared Variant Axis; `r` is −32768 exactly where `lead` is negative, and within ±`r_scale` elsewhere. Catches an imputed row clumped, an ambiguous indel looked up, and a marked row given an r |
| `clumps.greedy` | release | check | every row with lead L ≥ 0 names a row L of its Analysis's clump slice (across both components of a Hybrid, so a release rule) with `lead[L] = L`, observed, preceding it by \|z\| (from `z`) descending then shared Store Variant Index, on its chromosome and less than 10,000,000 bp away; a lead's `r` is +`r_scale`; a member's (`r` / `r_scale`)² exceeds its entry's `r2`, on Y its ancestry's `ld_stores_y` entry's and on MT its `ld_stores_mt` entry's, where it has one; and no Y row is clumped (lead ≥ 0) for an ancestry with no `ld_stores_y` entry, nor an MT row for one with no `ld_stores_mt` entry, either key absent included. Catches a lead weaker than its member, which ordering by raw p gives where p underflows, and a member outside the window or under r2 |
| `clumps.ancestry` | release | check | an Analysis's rows are all −4 exactly when the ancestry it is clumped as (its `assigned_ancestry`, or `unassigned_as` where that is blank) is blank or not a key of `ld_stores`, and every component records one `unassigned_as`; and its `n_loci_5e8` and `n_unclumped_5e8` are blank exactly then; `not_clumped` counts those Analyses by reason. Catches an Analysis with no LD Store counted as 0, and one with an LD Store left unclumped |
| `clumps.counts` | release | check | for each clumped Analysis, `n_loci_5e8` equals its rows whose `lead` is their own offset and `n_unclumped_5e8` its rows marked −1 or −3, both non-negative integers with `n_loci_5e8 + n_unclumped_5e8 ≤ n_hits_5e8`; a Hybrid's, in its one `analyses.tsv`, count both components' rows; each entry's `rows_absent` and `rows_ambiguous` equal the markers' counts. Catches counts that disagree with the arrays they count, imputed rows counted as unclumped, a Hybrid that counts one component, and more loci than hits |
| `clumps.reclump` | grid, sequence | check | runs only when `validate` is given the LD Stores (`--ld-store ANCESTRY=PATH`, each recorded Y Store with `--ld-store-y ANCESTRY=PATH` and each recorded MT Store with `--ld-store-mt ANCESTRY=PATH`), and is recorded as not run otherwise, which is not a pass. An ancestry whose recorded Y or MT Store is not given is not re-clumped, and the finding says so. Each given store's recomputed `provenance_sha256` equals its entry's; and for a seeded sample of clumped Analyses (at most 25 of those whose ancestry was given, drawn with the run's fidelity seed, `validate --fidelity-seed`, 0 unless given), clumped again from that LD Store as §18.1 says, `lead` and `r` agree row for row. The finding names the seed and the sample. It re-clumps with the step's own code (`opengwasdb.clumps.compute_clumps`), so it catches arrays changed after they were written, or clumped against another LD Store, not a defect in the step itself, which would write and re-derive the same wrong arrays; `clumps.greedy` and the tests' independent re-clump are the checks of the step. Catches the wrong LD Store, an absent row made its own lead, a present row marked absent, and a sign not flipped where a translated indel's A1 swaps |
| `by_variant.sample` | sequence | check | sampled index cells hold the codes and exact values the sequence holds |
| `completion.quality_table` | grid, sequence | check | the `completion_quality` table is complete, carries the columns its format writes (`n_below_floor` from 0.4.0), and names real Analyses; where it has #587's `n_observed` and `r2_pred_scoring`, it has both, each `n_observed` is at least 0, each method is `exact` or NULL, a row with imputed cells names one, and a scored row has an observed tag (§12.2) |
| `completion.below_floor_total` | grid, sequence | check | on a 0.4.0 completed component, each Analysis's `completion_n_below_floor_total` is a count, no greater than its quality rows' `n_below_floor` sum and no less than the largest one row's, and, where it has one row, equal to it; each less the skipped cells a Hybrid's crossover overwrote, which a 0.4.0 `crossover_overwritten` must record as `n_below_floor` (§12) |
| `completion.n_missing_column` | grid, sequence | check | `analyses.tsv` carries `completion_n_imputed_total` and `completion_n_missing_total`; the rules judging each total skip a table without it |
| `rho.members` | grid | check | a Rho Matrix records its provenance and carries its arrays |
| `rho.analyses` | grid | check | the matrix was estimated over the release's Analyses |
| `rho.lengths` | grid | check | `rho` and `n_null` hold one entry per pair of Analyses |
| `rho.values` | grid | check | rho is finite exactly where it has null support, and in `[-1, 1]` |
| `rho.variants` | grid | check | `variant_index` holds the variants the estimate used |
| `rho.overflow_only` | grid | fold | a Hybrid's Dense Component records exactly its Overflow-only Analyses, those the association scan finds no observed association for, as distinct ascending `analysis_index` values; a standalone Dense release records none |
| `layout.recorded` | grid | check | the three layout recordings describe the planes |
| `hybrid.recordings` | release | check | a Hybrid's outer recordings describe its Dense Component's planes |
| `subsets.indexed` | grid | check | every Indexed Variant Subset is self-consistent and value-equal |
| `eaf_orientation.readable` | release | check | the table the orientation rules read can be read |
| `eaf_scope.plan` | release | check | `eaf_scope` and the plan's `eaf` kind agree |
| `eaf_orientation.evidence` | release | check | every Analysis storing EAF carries orientation evidence, recorded alike twice |
| `eaf_orientation.unverified` | release | check, warning | names each Analysis whose orientation is `unverified`, but for one whose frequencies are the LD panel's |
| `eaf_orientation.panel_frequencies` | release | check, warning | names each Analysis storing the LD panel's frequencies (`eaf_source=reference_panel`), whose effect direction was not checked (§9.1, ADR 0123) |
| `fidelity.unsupported` | release | check | a source is given only for a Dense release |
| `fidelity.source` | grid | check | sampled source associations equal the stored ones |

`completion.quality_counts` counts cells on the existing `ASSOCIATIONS` scan,
without another plane read. An Analysis with **one quality row** is judged against
the final planes as a row of attempts (§12): `n_imputed` equals the imputed mask's
count, and the row's attempts equal imputed plus missing panel cells: on a grid, which
holds a missing cell at each skipped target, `n_imputed + n_missing + n_below_floor` (the
third from 0.4.0, each count read apart), and on a sequence, which holds no row at one,
`n_imputed + n_missing`, which may fall short of the rows held by as many as its
`n_below_floor`, as a missing row the source stored at a skipped target is carried; each
plus, on a Hybrid's Dense Component, the attempts its crossover overwrote
(`provenance.completion.crossover_overwritten`). A Ragged row's `n_imputed` is bounded
instead, since a fill superseded by a carried missing row is held as missing: at least
the imputed rows held, at most those plus the missing rows held. Dense off-panel
missing cells are excluded. With **zero quality rows**, both expected counts are
zero and the same comparisons apply, except that missing completion attempts are
not judged when recorded panel ancestry, Assigned Ancestry and blank
`completed_against` establish ancestry exclusion, or when the completion's
`provenance.completion.not_imputed` names the Analysis and its `completed_against` is
blank (below). Even then the imputed count must be zero. Missing quality rows alone do
not establish ancestry exclusion.

**Analyses left uncompleted by name** (*introduced in 0.4.0*, #579; the owner's ruling of
14 Dec 2026). `complete-hybrid --not-imputed FILE`, a JSON object of `analysis_id` to
reason, leaves the named Analyses Observed-Only although the ancestry filter matches them:
an Analysis whose `n` column counts studies has no `sample_size` that describes it. Each
keeps its observed cells, holds no imputed cell, and has `completed_against` and
`completion_reference_n` blank. Both manifests record them in
`provenance.completion.not_imputed`, a list of `{analysis_id, reason}` in `analysis_index`
order; a resumed completion keeps the list its checkpoint's `hybrid_completion` records. The
command refuses before writing an id the source does not hold, one the ancestry filter
leaves out already, an id named twice, a blank reason, and a list that would leave nothing
to complete. The rule `completion.not_imputed` (§20.0) holds the routing: an
ancestry-eligible Analysis with `completed_against` blank must be named, in both manifests
alike, and the record must be well formed, name only held Analyses, and name none that was
completed. A splice carries the record of its kept and added Analyses.

An Analysis with **more than one quality row** is not judged by either count
equality (owner ruling, 16 Nov 2026,
[#307](https://github.com/opengwas/opengwasdb/issues/307#issuecomment-6904046848)).
The table records block ids and attempt counts, not block-to-cell membership or
duplicate-resolution outcomes. Supported overlapping blocks can count the same
cell repeatedly, including fills collapsed or dropped under ADR 0072. The Store
cannot prove whether multiple rows describe distinct cells, so validation skips
their reconciliation, including apparently non-overlapping blocks. It cannot
detect lost fills or count transfers in these Analyses from quality counts alone.
`completion.quality_counts` judges a row as attempts; the release's totals are judged by
`completion.imputed_total` and `completion.missing_total`. No per-block comparison is made, and a block id is not interpreted as a genomic
interval or an external panel path. Malformed quality-table structure is reported by
`completion.quality_table`; `completion.quality_counts` also fails if its counts
cannot be read, including when selected on its own.

### 20.0a Validation Rules for 0.4.0

*Introduced in 0.4.0* (issue #517, ADR 0108 §8). The rules that judge a 0.4.0 release are
in §20.0's table: `manifest.cpra_normal_form`, `manifest.reference_sequence`,
`manifest.cpra_admission` and `manifest.dbsnp` after `manifest.format_stamp`;
`variant_table.cpra_sidecar`, `.source_cpra_sidecar`, `.cpra_shape`, `.cpra_unique`,
`.source_cpra` and #524's `.rsid_integer_index` and `.rsid_alias_index`, each in the place
of the 0.3 rule it replaces, which is not judged on 0.4.0; and `variant_table.ref_alt`,
`.indel_left_aligned` and `.rsid_dbsnp`, which read a Byte Genome or a dbSNP table the run
is given (§20.1). Each judges a 0.4.0 release and is not judged on an earlier one; that an
earlier release carries no 0.4.0 entry is `manifest.format_stamp`'s check (below). A
Hybrid's Dense Component, which carries no Variant Table (§16), is judged by the
`manifest.*` rules alone. The rules that name an ALID, a `source_alid` or a string rsID
(`variant_table.alid_sidecar`, `.source_alid_sidecar`, `.rsid_index`, `.rsid_rows`,
`.indel_order`, `.source_alid`) judge 0.3.0 and earlier alone.

Validation can read the Variant Table and CPRA sidecars after the query reader refuses
an rsid declaration or sidecar. `manifest.dbsnp` checks the declaration and compares
counts against readable sidecar headers. A forbidden Dense Component declaration also
fails `hybrid.component` and prevents targeting the component's grid. A fault in the
shared root's rsid data leaves an otherwise valid Dense grid available for validation.
The two rsid index rules report missing and malformed sidecars.
Alias membership checks skip a readable integer index whose rule has reported a fault.
They report an absent or unreadable integer index when aliases require it. When the
alias rule runs on its own, it checks the integer index against the Variant Table
even if the Alias Index is empty. The dbSNP sample requires both index rules and the
declaration rule to pass.

`manifest.lift_reference_changed` fails a 0.4.0 release built under `admission/17`,
which dropped what `admission/18` keeps: lifted SNVs whose GRCh38 REF is the source's
other allele (#540), and GWAS-SSF rows whose `hm_code` is 14, 15 or 16 whose raw
position checks out against dbSNP (#542). Its finding names both.

`manifest.cpra_admission` judges `dropped` against the reasons of the rule set it
records. `admission/18`'s reasons are `admission/17`'s and `lift_rsid_disagrees` (§4.0,
#543), so an `admission/18` release without that key, built before lifted sites were
checked against dbSNP's placements of their source rsids, fails it, naming the key, and
an `admission/17` release carrying it fails too. `manifest.cpra_admission_membership`,
behind it, reads a Hybrid's shared counts against the same set.

Two registered rules change what they judge from 0.4.0: `manifest.format_stamp` fails a
release stamped 0.4.0 without `cpra_normal_form`, and one of an earlier stamp that
carries it (ADR 0108 §8), which is the one check that a release before 0.4.0 carries
none; `clumps.declared` accepts a 0.4.0 release as it accepts a 0.3.0 one
(§18.1). `variant_table.alid_index`, `variant_table.rsid_index` and
`variant_table.rsid_rows` are 0.3's; the four rsid rules above are 0.4.0's (issue #524,
ADR 0110).

### 20.1 Validation and inspection CLI interface

Command-line validation (`ogdb validate`) and inspection (`ogdb info`) provide both human-readable text output (default) and machine-readable JSON output via `--format json` (issue #175, ADR 0042):

- `ogdb validate <store> --format json` outputs a single JSON object on `stdout`:
  ```json
  {"ok": true, "errors": [], "warnings": [], "findings": []}
  ```
  On failure (`ok=false`), it outputs the JSON object containing the recorded error strings on `stdout` and exits with a non-zero exit code. On success, `stderr` is empty.
  `findings` names the rule behind every record (§20.0, ADR 0074, issue #378): each
  item is an object of exactly `rule`, `severity`, `target` and `message`, all
  strings, where `severity` is `error`, `warning` or `skip`, `rule` is a name from
  §20.0's table, `target` is the part of the release the rule judged — `.` for the
  release, `data.zarr` for a Dense grid, `data.zarr/ragged` for an association
  sequence, `dense` and `dense/data.zarr` for a Hybrid's Dense Component — and
  `message` is the same string the rule's entry in `errors` or `warnings` holds,
  or, for a skip, the reason ADR 0074 records for it: the rules that blocked it, or
  the rule's own reason for having nothing to judge. A skipped rule appears once per
  target it could not judge, one record whose message names every rule that blocked
  it in the order it looks them up, so a release where a rule never ran is not
  indistinguishable from one where every rule passed. The order is deterministic:
  rule order, as §20.0's table lists the rules, then target order; a rule's failures
  and warnings on a target come before its skip of that target, and a rule is one or
  the other, never both. A rule that enumerates something the store holds unordered
  — a Zarr group's members above all — sorts it, so the tiers of a Top-Hit Index are
  named by threshold and then by name, strictest first (`p_5e_08`, `p_5e_06`,
  `p_5e_04`), a tier whose threshold will not parse last; and the nodes
  `zarr.format` walks are named by path. `ok`, `errors` and `warnings` carry the
  messages and the verdict they carried before this key, and `errors` and `warnings`
  remain the `message`s of the `error` and `warning` records in that order. Order is
  the one thing that changed: a release that named the same defects in a different
  order on each run names them in one.
- `ogdb validate <store> --ld-store ANCESTRY=PATH …` gives the LD Stores the Clumps were
  written against, and runs `clumps.reclump`, which is recorded as not run without them;
  `--fidelity-seed S` seeds its sample (§20.0, ADR 0106).
- `ogdb validate <store> --byte-genome PATH` (from 0.4.0, ADR 0108 §8; the option §2
  names) gives a Byte Genome and runs `variant_table.ref_alt` and
  `variant_table.indel_left_aligned`, which are recorded as not run without it; a release
  before 0.4.0 is not judged by either. `--fidelity-seed S` seeds their samples
  (§20.0a). Without it `validate` reads no reference: the manifest carries the digest.
- `ogdb validate <store> --dbsnp PATH` (from 0.4.0, issue #524) gives the derived dbSNP
  table (`opengwasdb derive-dbsnp-rsids`, §4.0) and runs `variant_table.rsid_dbsnp`, which
  is recorded as not run without it; a release before 0.4.0 is not judged by it.
  `--fidelity-seed S` seeds its sample (§20.0a).
- `ogdb validate <store> --n-workers N` reads each Dense grid's association scan on N
  forked workers, one band a worker at a time, and reports exactly what one process
  reports: the same records, in the same order, text and JSON (§20.0, issue #315).
  An association sequence's windows, its variant-centric index's, and a 0.4.0 Store
  Variant Table's blocks of rows are read the same way (issue #599).
  `N` is at least 1, and 1, the default, reads every band in one process. A worker
  holds one band, which the decoded-band budget bounds (issue #254): a worker's cost is
  its private memory, beside its proportional share (PSS); its `VmHWM` also counts the
  pages it shares with the driver from the fork, which are the driver's. A failure of
  the worker pool itself -- a worker that dies, a fork the host refuses -- ends the run
  with an error naming the band whose result the pass was waiting for; no finding is
  reported about a read that never finished. A worker's failure to read its own band is
  a finding, as it is in one process.
- `ogdb info <store> --format json` outputs a single JSON object on `stdout` representing the store release manifest with decomposed structured encoding:
  ```json
  {
    "store_id": "...",
    "release_id": "...",
    "format_version": "0.2.2",
    "primary_layout": "dense",
    "association_coverage": "gwas",
    "completion_state": "observed_only",
    "reference_assembly": "GRCh38",
    "encoding": {
      "version": 3,
      "z": {"kind": "int16_fixed", "scale": 1024},
      "se": {"kind": "float16"},
      "eaf": {"kind": "absent"}
    }
  }
  ```
  It also carries `provenance`, the manifest's `provenance` object as it is (a spliced
  release's `lineage` among it, §2b), and `n_analyses`, the row count of the release's
  `analyses.tsv` (ADR 0112 §12). With `--fingerprint` it adds `fingerprint`, the
  release's content fingerprint, `{"algorithm": "opengwasdb-release-fingerprint-v1",
  "sha256": …, "n_files": …}`, the value a splice records as `source_fingerprint` (§2b,
  ADR 0112 §9), so a registry can compare a live release with a splice's parent through
  `info` alone. The text output is unchanged.

  With `--analysis-map` it adds `analysis_map`, a list of `{"analysis_id": …,
  "analysis_index": …}`, one per Analysis, in `analysis_index` order: the physical order
  of the Analysis axis (§7a keys rows by `analysis_index`, so the table's row order is not
  it), with `analysis_id` the string the table holds and `analysis_index` an integer (#596,
  opengwas/opengwasdb-stores#626; stores ADR 0023 has the registry read it through `info`).
  It comes from the same read of the same `analyses.tsv` that `n_analyses` counts, the
  Hybrid's for `<release>/dense`, and nothing else is read: no plane is opened, and the flag
  opens no file `info` without it does not. The map is
  stated only for a table that numbers its Analyses: a header that names `analysis_index`
  and `analysis_id` exactly once each (a reader keyed by column name would silently take
  the last of two), no row with fewer cells than the header (a blank cell is a value; a
  missing one means the record was cut short, perhaps within its `analysis_id`), at least
  one row, the findings of `analyses.analysis_index` and `analyses.analysis_id` (§20.0, the
  same parse and messages), no row whose `analysis_id` is blank, and a row count the
  manifest records apart from the table: on a spliced release none of `manifest.lineage`'s
  findings against that table (§2b: its last entry's `n_analyses_after` is the table's row
  count), otherwise the builder's `provenance.n_analyses`, an integer equal to the row
  count. Both are judged on the manifest `info` already holds (the Dense Component's own,
  for `<release>/dense`), since a table cut at a row boundary still numbers its rows
  `0..n-1`; a manifest that records neither has no map, because its rows cannot show they
  are all of them, and a content digest does not stand in for the count. A table that is
  not UTF-8 text, as one cut inside a multi-byte `analysis_id` is, is refused the same way,
  by name. Otherwise `info` prints nothing on `stdout` and exits
  1 with `error: <path>: AnalysisMapError: <analyses.tsv path> <reason>`, naming the
  first ten findings and counting the rest; never a partial map. With `--content-digest`
  the map is read inside the same observation and refused the same way. Without the flag
  `info` reads and prints what it did before. `--analysis-map` without `--format json` is
  refused (exit 2) rather than ignored.

  With `--content-digest` it adds `content_digest`, `{"algorithm":
  "opengwasdb-store-content-sha256-v1", "sha256": …}` (lowercase hex), a digest of every
  path and every byte under the directory `info` was given (#579, ADR 0119,
  opengwas/opengwasdb-stores#627; stores ADR 0023 has the registry read it through `info`).
  It is opt-in: it reads the whole release, so it costs what reading every file costs, and
  without the flag `info` reads what it read before and adds no key. `--fingerprint` is
  unchanged and the two may be given together. `--content-digest` without `--format json`
  is refused (exit 2) rather than ignored. The `sha256` is computed as follows:

  1. **List** every regular file under the directory, recursively, by its path relative to
     that directory: `/`-separated, each name the bytes the filesystem holds (not
     re-encoded). Directories contribute only through the files in them.
  2. **Sort** the files by the bytes of that relative path.
  3. **Hash**, with one sha256 over all files in that order, for each file: its path's
     length as an unsigned 64-bit big-endian integer, the path, its content's length as an
     unsigned 64-bit big-endian integer, and its content. Both lengths frame what follows,
     so no two different sets of names and bytes share an input.

  Nothing else enters the hash: no mode, owner, timestamp, device or inode, so a copy or a
  move of the same files gives the same digest. Those are read, but only to check that the
  release holds still (below).

  **One observation.** With the flag, `info` takes an inventory of the release before
  anything else opens it, the manifest included, and takes it again after it has read
  everything it prints: the manifest, `analyses.tsv`, `regions.tsv`, the `--fingerprint`
  and the content digest. The inventory records the device, inode, size, modification time
  and change time of the release directory, of every directory under it and of every
  regular file. A Dense Component's reader also consumes two of its Hybrid's files: when
  the named directory is called `dense` and its parent holds a `manifest.json`, the reader
  reads that manifest whole to tell it is a component, then counts the parent's
  `analyses.tsv`. These two are inputs of the run, though not of the digest. Each must be
  a regular file, not a link or special file, and is refused by name otherwise, before any
  reader opens it. The inventory records their stamps and the parent directory's. A
  release of any other name has no parent file read, and none is looked at. Each directory
  is opened from its parent without following a link and held to its stamp. Each file is
  opened the same way and held to its stamp before and after its bytes are read. The
  second inventory must equal the first. So the metadata and the digests on `stdout`
  describe the same files, and a change made meanwhile is refused, even if it was put back
  or left every byte equal (a directory swapped for a copy of itself), as far as those
  stamps show it. It does not make the filesystem atomic: a change that leaves every
  recorded stamp as it was is not seen.

  The checks cover the named directory, what lies under it, and a Dense Component's two
  Hybrid inputs. A link among the path's ancestor directories is followed as the system
  follows it; only the last component must not be a link.

  Any of these is refused by name, exit 1, with nothing on `stdout`. The first inventory
  refuses a link, a special file, a directory it cannot list and a missing manifest
  before any reader opens the release; a file it cannot read is refused when it is read:
  - a release path that is a symbolic link or not a directory;
  - a symbolic link anywhere under it, the manifest included: a link's target's name is
    not content, and its target's bytes are another file's;
  - an entry that is neither a regular file nor a directory, so a FIFO cannot block
    `info`;
  - a directory or file that cannot be read;
  - no regular `manifest.json` in the inventory;
  - for a Dense Component, a Hybrid `manifest.json` or `analyses.tsv` that is a link or
    special file;
  - a file or directory whose stamp changes while it is read, or whose bytes read differ
    from its size;
  - a second inventory that differs from the first. An error raised while the release was
    changing is reported as that change;
  - a Store `info` cannot open (an unreadable, incomplete or unsupported manifest, say):
    with the flag it is `error: <path>: <exception type>: <message>`, never a traceback.
    Without the flag `info` fails as it did before.

  These refusals, the FIFO's included, hold only with `--content-digest`: without it
  `info` opens the release as before, and a FIFO at its manifest blocks it as before.

  Files are read a chunk at a time, and only one file's chain of directories is open at
  once: beyond the inventory itself, memory and open descriptors do not grow with the
  release.

  The Dense Component of a Hybrid, given as `<release>/dense`, answers `info` as a Store
  Release of its own, so `info <release>/dense --format json --content-digest` digests that
  component alone, its paths relative to `dense/`. A change to the Overflow changes the
  Hybrid's digest and not its Dense Component's.

  The digest says only that two snapshots hold the same bytes. It does not replace the
  fingerprint a splice records, a splice's proof, or a release's validation. A test
  vector, computed with `printf` and `sha256sum`: a directory holding `manifest.json`
  (`{}` and a newline), a file named `a`, tab, `b`, newline, `c` holding `xyz`, and an
  empty file `d/e` has `sha256`
  `4226027e2b45308b4865e7a12438d261d7e80f0ffde82997c792dd014b0d0826`
  (`tests/test_release_fingerprint.py`).
- `ogdb splice-release SOURCE DESTINATION --drop ID[,ID…]` writes a new Store Release of
  SOURCE's Store at DESTINATION without the named Analyses, physically and renumbered
  (ADR 0112; #521). SOURCE must be a Reference-Completed Hybrid at `0.3.0` or `0.3.1`.
  The drop preserves SOURCE's format stamp, leaves SOURCE untouched, and requires a new DESTINATION. Before anything is staged it refuses, by name,
  a DESTINATION that is SOURCE, lies inside it or exists, an id SOURCE does not hold, one
  named twice, a drop that leaves no Analysis or switches the ancestry filter's fallback
  (§12, ADR 0028), a Rho Matrix estimated under another `grid_n` or `method` or whose
  `overflow_only` record the reader refuses (#496), a kept Analysis whose
  `completion_n_missing_total` is blank, and every missing or mismatched input of a post
  step: `--ld-store ANCESTRY=PATH`, `--ld-store-y ANCESTRY=PATH` and
  `--ld-store-mt ANCESTRY=PATH` for the exact ancestries recorded in each of SOURCE's
  Clumps maps `ld_stores`, `ld_stores_y` and `ld_stores_mt`, respectively. Each Store
  must match its recorded identity (§18.1). An absent Y or MT map requires no flags for
  that chromosome. SOURCE's Dense Component and Ragged Overflow must agree on the
  ancestries and Store identities in all three maps. The splice also requires `--indexed-subset
  NAME=PATH,POLICY` for each Indexed Variant Subset SOURCE carries, whose list's sha256 is
  the recorded `input_sha256` and whose POLICY is an `--overflow-only` policy (§10b). A
  drop uses no `--source-record` attestation: its lineage entry's `source_record` is
  `null` (ADR 0112 §12). An off-panel variant that only dropped Analyses
  observe leaves the shared axis, and every sidecar, `dense_to_shared.npy` and Overflow
  `variant_index` are renumbered with it. Kept Dense columns and Overflow segments are
  carried code for code; the tiers, Top-Hit Counts, Clumps, `by_variant`, each subset and
  the overview are rebuilt by their owners; kept Rho pairs are carried byte for byte. It
  publishes only after every kept Analysis decodes to SOURCE's values in every plane
  (`eaf` included, where an imputed cell reads the panel's) and segment, SOURCE's own
  question set asked of both releases and projected through the maps answers the same,
  exactly (`eaf` included: a drop carries every kept code byte for byte), after the
  spliced shared axis is found to be SOURCE's under the map, every dropped id is refused
  as unknown, every removed variant is absent, and `validate` passes with all the
  clumping reference maps used to rebuild the Clumps. Before validation, the splice
  checks that DESTINATION has Clumps exactly when SOURCE does, with the same pinned
  reference identities. DESTINATION must also carry exactly SOURCE's Indexed Variant
  Subsets, with each list's pinned `input_sha256` and counts consistent with its
  `--overflow-only` policy.
  `--prove-only` refuses `--reason` because a proof writes no lineage. A drop-only proof
  refuses `--source-record`. An add or replacement proof uses it to check the
  Increment's pins when SOURCE needs an attestation. The proof holds the spliced shared
  axis to SOURCE's under the map before it opens the spliced release for any query.
  It refuses a mismatch there.
  With `--prove-only` DESTINATION is a release the same request already spliced from
  SOURCE. DESTINATION's last `provenance.lineage` entry must also match the requested
  Increment's `release_id` for an add or replacement. The splice checks the same
  pins on both releases, then runs those proofs and `validate` again with all clumping
  reference maps.
  `--n-workers N` sizes every banded pass of the run, planning's count of the dropped
  Analyses' failures and its read of the Overflow `variant_index` for the rows a drop
  prunes, the Dense surgery (each shard-row band of every plane written whole, kept and
  added columns together, its exception tables re-keyed band by band and streamed into
  their one shard), the Overflow surgery's windows of whole output shards, the spliced
  axis's dbSNP lookup and its Variant Table's BGZF blocks (deflated on threads, the bytes
  htslib writes), both tiers' top-hit scans, an add's Rho pairs (the banded read of the
  spliced grid at the matrix's thinned rows and the per-pair MLE, in the surgery and again
  in the proof), each Indexed Variant Subset's rebuild (its plane copy and side-table
  re-key, §10b), the Dense cell proof's one pass over SOURCE's, the Increment's and
  the spliced grids, the Overflow cell proof's windows of whole chunks of the spliced
  rows (each chunk of each Overflow plane of SOURCE, the Increment and the spliced
  release read at most once, and only SOURCE's chunks its kept segments touch: on
  OGS-00011 4,408, 970 and 3,480 chunks, each once, in 37.7 s at 32 workers), the answer
  proof's walks (each release asked its question set, two or four, at once
  where memory holds them, else one at a time), and `validate`'s scan, each capped by a quarter of available
  memory; without it, a splice uses every CPU it may run on (#599). The answer is the same
  at any size.
  It prints one JSON object without writing to either release. `--plan` checks every
  refusal, by the one provenance check the writer also applies (ADR 0112, amendment 2,
  #597): on both manifests of SOURCE and of an Increment, each indexed record in its
  writer's shape (`se_out_of_range`'s `observed` and `imputed`; `crossover_overwritten`,
  on the Dense Component only, its format's counts), a count per Analysis of its own
  input; each known keyed list a list of records naming distinct Analyses of that input;
  no `analysis_index` anywhere; no positional counts under `completion`, through lists
  too, outside the indexed records; SOURCE's root `sample_size_repair` as
  `repair-sample-sizes` writes it, no line counting more rows matched and unmatched than
  it routed (its lines and `flagged` then filtered to the kept); SOURCE's root
  `effect_rescale` as `rescale-effects` writes it, its lines filtered the same way; and
  no repair or rescale record in an Increment. The plan also makes the provenance join the write
  writes: each per-Analysis list resolved against the kept, dropped and added Analyses,
  a sparse list joined as each side holds it, and a keyed list one input lacks rebuilt
  where its absence says what each record is and refused where it does not (an
  Increment without SOURCE's `eaf_orientation.analyses`). The joined root
  `eaf_orientation.analyses` must hold a record for every kept and added Analysis that
  owes one, as `validate` requires (§9.1: `eaf_scope=association` with a recorded
  outcome), or the plan is refused naming the input. `analyses.tsv`'s `eaf_source` (§7a)
  is kept where either input records it: the other input's rows are blank, which is
  what an absent column means, the study's own frequencies, and the answer proof holds
  them blank and sets the column aside on that side (ADR 0123). The splice reads each input's root
  and Dense manifests once, before anything else of that input, SOURCE's before its
  fingerprint, and refuses by name a block on the way to a checked record that is held
  but is not a mapping (a null Dense `completion` included) before any planning read uses
  it. The plan's checks, the join and the lineage's `source_fingerprint` are of those
  manifests: every planning decision reads them, typed, never the files again (an
  Increment's schema and indexed records beside SOURCE's, the pins, the planes, the
  names and the dispute records the join and the merge carry, the Admission rules). A
  0.4.0 add's pins are the Increment build's own check of SOURCE and its attestation
  (`IncrementTarget`), judged on those manifests and on the fingerprint the splice took
  after reading them, so SOURCE is not read or inventoried a second time for them. A
  manifest of either input changed since they were read is refused as soon as the
  reader's own checks have opened that input again, before anything is judged on it; as
  the plan ends and again once the post steps' inputs are checked, before anything is
  staged (`--plan` included); as the write stamps the join, once each manifest's join is
  held to the staged copy and before the post steps rebuild anything or a proof begins;
  by `--prove-only` once its post steps' inputs are checked, before its proof begins; and
  at the end, at every format and whether or not its proof is deferred, before the splice
  publishes or `--prove-only` passes, and at 0.4.0 again as the very last check, after
  the reference files and both fingerprint walks, so a fact recorded once a walk has read
  the manifest it changes is refused too. A manifest counts
  as changed when its bytes differ, when it is gone, or when its file is not the one read
  (its device, inode, size, mtime or ctime differ): an in-place writer that writes the
  same bytes back, as rebuilding the Clumps does (§18.1), still replaces the file. So a
  fact recorded in place in either input's manifests (`amend_provenance`,
  `set_manifest_entry`, §21.4) while the splice plans or once the copy was taken refuses
  the splice and publishes nothing, never a release whose lineage names the fingerprint of
  the release before it. These checks read the two manifests of each input at each of
  those points, and nothing else: they are not a lock. A change that touches neither
  manifest is left to the 0.4.0 fingerprint check and the registry's parent check, and
  one made after the last check to the registry's (ADR 0112 §9). With `--plan` it prints
  one JSON object without writing: the maps (`analysis_map`, by `analysis_id`; `shared_map`, its
  `n_before`, `n_after` and `n_removed`), the variants removed, and `phases`, each with
  its `name` and the `work` it will do. Otherwise stdout is one JSON object: the plan's
  keys, `release_id`, the `validate` verdict as `validate --format json` gives it, the
  post-step counts (`n_associations`, every Dense cell holding a value and every Overflow
  association; `n_top_hits`; and with Clumps `n_loci_5e8` and `n_unclumped_5e8`), the
  proof's counts, `elapsed_s`, and `phases`, each with its `seconds`. Progress goes to
  stderr. `--add INCREMENT` adds or replaces Analyses under the same post-step input
  rules with the additional pins and proofs specified in ADR 0112 §3, §8 and §11.
  `--defer-proof` (#579) writes the release without the proof and `validate`: the report's
  `proof` and `validate` are `deferred`, the lineage entry records `proof: deferred` (§2b),
  and `--prove-only` proves it later, unchanged. It is refused with `--plan` or
  `--prove-only`.

### 20.2 Phenotype-SD estimation CLI interface

`ogdb estimate-phenotype-sd <manifest.tsv> <out.tsv>` estimates the per-Analysis
phenotype SD used to standardise continuous-trait effects (§7, §7a; ADR 0029)
from a canonical `analyses.tsv` (ADR 0034), needing no caller-pre-extracted
arrays (issue #176):

- `MANIFEST_PATH` is read through the same column-alias resolver as every other
  manifest. It supplies `analysis_id`, `source_file`,
  `source_reader_capability`, `sample_size`, and the caller-chosen
  `original_sd_method`. Each row's capability resolves a `SourceReader` through
  the registry; an unknown capability is rejected naming the registered set.
- `--af-source source` estimates from the source's own `se`/`eaf`;
  `--af-source reference` (with `--af-reference`, a frequency table or LD panel
  directory, and `--af-reference-ancestry` for the latter) estimates from the
  source's `se` and the reference's A1-oriented frequency at each variant.
- The output TSV is keyed by `analysis_id`, in input order, and carries the
  shared-core `analyses.tsv` spellings so a caller merges rather than
  translates: `analysis_id`, `original_sd`, `original_sd_method`,
  `original_sd_dispersion`, `notes`. A missing or unusable `sample_size` writes
  `original_sd_method=unavailable` with a blank `original_sd` — an explicit
  unresolved outcome, never a fabricated value.
- Results are order-preserving and independent of `--n-workers`.
- An optional `eaf_source` column of `reference_panel` says a source's frequencies are
  the LD panel's (§7a, ADR 0123). Such a row's `estimated_from_reference_maf` is
  estimated from the frequencies its own file holds, which are the panel's, whatever
  `--af-source` says; its `estimated_from_source_maf` is refused, naming the Analysis.

The command **computes** the number; it does not choose the method tier, the
tolerance, or whether a disagreement blocks a release. Those remain registry
acceptance policy per ADR 0029, and the manifest column is read, never inferred
from whichever arrays happen to be present.

### 20.3 Column Map: reading a tabular collection

A Source Collection whose files are tabular summary statistics may be read
through a **Column Map** (ADR 0063, issue #281): a TOML file declaring the
provider column for each field and the conventions its values follow. A
manifest row opts in with `source_reader_capability = opengwasdb.column-map`;
`resolve-analyses`, `build-dense-vcf`, `build-hybrid`,
`build-hybrid-from-catalogue` and `extract-variant-reference` take
`--column-map PATH|NAME`, where `NAME` is a
built-in map (`gwas-ssf`, `finngen-r13`). A built-in name that is also a file
in the working directory is refused as ambiguous.

- **Keys.** `column_map_version` (`1`), `name`, `[columns]` and
  `[conventions]` are required; `description`, `[optional_columns]` and
  `ignored_columns` are optional. Anything else is refused.
- **Fields.** `chromosome`, `position`, `effect_allele`, `other_allele`, `ref`,
  `alt`, `beta`, `odds_ratio`, `z_score`, `standard_error`, `frequency`,
  `p_value`, `ci_lower`, `ci_upper`, `confidence_interval`, `sample_size`,
  `rsid`, `variant_id`. A value is one column name or a list of spellings, of
  which a file carries at most one. `[columns]` must be present in every file,
  and `[optional_columns]` are read when present. `chromosome`, `position` and
  the allele convention's fields are required, and at least one of `beta`,
  `odds_ratio` and `z_score` must be declared. The field a column maps to is its
  effect type.
- **Conventions.** `missing_values`, `unmapped_columns`, `alleles`,
  `position_notation`, `chromosome_spelling` and `genome_build` are always
  declared. `frequency_allele`, `p_value_form`, `confidence_interval_separator`
  and `rsid_separator` are declared exactly when their column is. Every value
  comes from a closed vocabulary (ADR 0063 lists them). A value the reader
  cannot honour (`plink`, `neg_log10_p`, `other_allele`) is refused with its
  reason. Nothing is defaulted.
- **Reading.** The file is presented to the GWAS-SSF reader in GWAS-SSF's
  columns, and every undeclared column is renamed out of reach. These are
  failures, never skipped rows:
  - a declared column the file lacks;
  - a field the file names twice;
  - a column `unmapped_columns = "refuse"` did not expect;
  - a statistic that is neither a number nor a declared missing token;
  - an effect allele naming neither `ref` nor `alt`;
  - an interval that does not contain exactly one declared separator;
  - a row longer than the header.

  A shorter row has omitted trailing empty cells; it is padded at the trailing
  edge only, so those cells enter the declared missing-value rules exactly as
  explicitly empty cells do.
- **Agreement.** These are refused before any source is read:
  - a mapped row with no `--column-map`;
  - a `--column-map` no row reads through;
  - a row whose build is not the map's `genome_build`;
  - a row with no build of its own, no CLI fallback, and a `per_analysis` map.

  A mapped row's build is its own, else the CLI fallback, else the map's; no
  builder default applies to it.
- **Provenance.**
  - A mapped Resolution Record's fingerprint carries
    `resolution_config.column_map = {"name", "sha256"}`; an unmapped record
    omits the key, so its digest is unchanged.
  - A Dense or Hybrid store built through a map carries the same object as
    `manifest.json` `provenance.column_map`.
  - `sha256` is the checksum of the map file's bytes.
  - A checkpointed Hybrid build records the map (a built-in's name or a file's
    absolute path) and refuses to resume once it has changed.
  - The variant-reference artifact records no map.

### 20.4 Observed-view check CLI interface

`opengwasdb check-observed-view SOURCE TARGET --seed N --output verdict.json [--n-random 1000]`
(the **Observed-View Check**, issue #289, stores ADR 0037) compares an Observed-Only Dense
release `SOURCE` with the Reference-Completed Dense release `TARGET` completed from it, and
confirms every observed association survived completion unchanged. Reference completion
replaces its Store under the same id, so this check gates the swap.

**A 0.4.0 `TARGET` carries `r2_pred`, not `imputed`** (§15.1, epic #556). Every rule of this
section that names the mask holds for a 0.4.0 pair in this form, on Dense, Hybrid and
Ragged alike: an observed cell is one with Z and SE present and code 255, and an imputed
cell one with Z and SE present and a code from 1 to 254. Where the text says
`imputed == 0`, read `r2_pred == 255`; where it says marked imputed, read a code other
than 255. So a cell the source observed must carry 255 in `TARGET` (else
`observed_marked_imputed`), as must a Hybrid crossover; and `imputed_mask_invalid` counts a
code of 0, or a code other than 255 on a cell whose Z or SE is missing. A completed 0.4.0
`TARGET`, or its Dense Component, with no `r2_pred`, or carrying `imputed`, or whose `r2_pred`
is not stored as `uint8` with fill value 255 (judged on the array as stored, before any code
is read, so a wider plane is never narrowed into a code it does not hold), is refused (exit
`2`). The 0.3 series and earlier keep the `imputed` rules as written. The Dense check, and a Hybrid's
Dense Component through it, enforce this form (#560), and so does the Ragged check (#561). A Hybrid's Overflow holds no mask of either kind, and a crossover folded into the Dense Component carries code `255` and no score (#562).

- **Exhaustive axis check.** Every `SOURCE` variant is mapped to `TARGET` by its key, and the
  map must be complete and strictly increasing (order preserved). Both releases must list the
  same Analyses in the same order (compared by `analysis_id`, not by every column, since
  completion rewrites `analyses.tsv`). For 0.4.0 Dense and Hybrid releases the checker requires
  equal CPRA normal forms (§21.2), including the Byte Genome sequence digest. It reads exact
  CPRAs from the memory-mapped sidecars and refuses an unreadable or structurally invalid sidecar.
  For earlier formats the mmap'd ALID index is used where
  it covers a row, and an ALID wider than its key (§1, issue #127), or a release with no index,
  is read from the variant table, so a long indel is mapped and never reported unmapped. A
  row recovered from the table is searched against both the other release's index and its
  unindexed rows, so either release, or both, may lack the index.
- **Sampled cell check.** Whole `SOURCE` chunk-rows (the inner chunk height of `SOURCE`'s `z`,
  across all Analyses), compared against the `TARGET` rows they map to. A chunk-row is chosen by
  one or more strata:
  - `random`: `--n-random` rows drawn uniformly with `numpy.random.default_rng(--seed)`; a
    grid with fewer chunk-rows is sampled whole;
  - `chrom_edge`: the first and last chunk-row of every run of one chromosome;
  - `final_partial`: the last chunk-row;
  - `writer_band_boundary`: the chunk-rows whose spans hold the `TARGET` rows either side of
    every row where the completion writer's band starts, whose height is derived from `TARGET`'s `z` by the writer's own rule
    (`completion_band_rows` over the shard height, or the inner chunk height when unsharded).
    Neither height is a constant of this check.

  Each chunk-row owns a **span** of `TARGET` rows. The spans partition the completed axis: a
  span starts after the previous chunk-row's last mapped row and ends at its own, the first
  starts at row 0 and the last runs to the end. Every `TARGET` row, inserted panel rows
  included, is therefore in exactly one chunk-row's span, and sampling every chunk-row examines
  every `TARGET` row. Per chunk-row, over its span: each source-observed cell (Z and SE both
  present, read through each plane's missing marker, §15) has identical decoded Z, SE and EAF
  (NaN equals NaN) and is not marked imputed; no
  source-missing cell is observed with `imputed == 0` (0.4.0: code 255); and no inserted panel
  row carries an observed cell with `imputed == 0` (0.4.0: code 255). Before cells are
  classified, every sampled `imputed` value must be 0 or 1 (0.4.0: every `r2_pred` code
  valid by §15.1; `imputed_mask_invalid`) and every sampled cell, in `SOURCE` or `TARGET`
  and on inserted rows, must have Z and SE both present or both missing
  (`z_se_missingness_mismatch`, §20). An infinite value is a value: `inf` equals `inf`, and
  `inf` against a number is a `*_mismatch`.
- **Verdict.** One JSON object, written to `--output` (which must be in an existing directory)
  and printed on `stdout`. `seed` is required so every verdict is reproducible from its record.

  | key | meaning |
  |---|---|
  | `seed`, `n_random` | the sample's inputs |
  | `source`, `target` | `store_id`, `release_id` and `path` of each release |
  | `analyses` | `n_parent`, `n_child`, `identical` |
  | `axis` | `n_parent`, `n_child`, `parent_rows_unmapped`, `order_preserved`, and `parent_rows_unindexed` / `child_rows_unindexed` (rows read from the variant table) |
  | `geometry` | `parent_chunk_rows`, `n_parent_chunk_rows`, `completion_band_rows` |
  | `bands_checked`, `bands_by_stratum` | distinct chunk-rows; per stratum, overlap-inclusive |
  | `bands` | each checked chunk-row: `band`, `parent_rows`, `strata` |
  | `bands_with_mismatch` | chunk-rows with a nonzero failing counter |
  | `totals` | below |
  | `max_abs_diff` | `z`, `se`, `eaf`: the largest gap over cells where both sides are finite; a NaN against a number is counted in `*_mismatch`, not here |
  | `failures`, `passed` | the failing names, and whether there are none |
  | `seconds` | timing; informational |

  `totals` sums over the sampled chunk-rows. Informational fields never fail the check:
  - `cells_compared` (informational): sampled `SOURCE` rows × Analyses. It excludes inserted
    `TARGET` rows, which `inserted_rows` counts, so it is comparable across spans.
  - `parent_observed` (informational): the sampled `SOURCE` cells with Z and SE both present.
  - `inserted_rows` (informational): the inserted `TARGET` rows (not mapped from any `SOURCE`
    row) in the sampled spans.
  - `missing_now_imputed` (informational): source-missing cells that `TARGET` holds present
    (Z and SE both present) and flagged imputed, which is what completion is for.
  - `parent_rows_without_finite` (informational): sampled `SOURCE` rows with no observed cell.
  - `infinite_cells` (informational): the sampled cells, in `SOURCE` or `TARGET`, whose Z or
    SE is present and infinite. They are reported and never fail the check: a release before
    format 0.2.3 stored a source SE above the plane's range as `+inf` (issue #337).
  - `se_out_of_range_left_out` (informational): sampled `SOURCE` cells whose SE is above
    65,504 that `TARGET` holds missing and unflagged -- completion left them out (§12, issue
    #338). Only a `SOURCE` before format 0.2.3 completed into a `TARGET` at 0.2.3 or later has
    any; such a cell is set aside, not compared or counted as lost.
  - `se_out_of_range_miscounted` and `se_out_of_range_unaccounted` (failing), decided per
    Analysis over the whole sample, and explained in the verdict's `se_out_of_range` record:
    the first counts Analyses whose `TARGET` `n_missing_se_out_of_range` is not exactly
    both parts `TARGET`'s completion records in `provenance.completion.se_out_of_range`
    plus `SOURCE`'s count where that is known (a `SOURCE` before 0.2.3 has none: unknown,
    not 0, §7a; the record's `source_counts` is then null) -- or is blank, never read as
    0, or whose parts are not recorded, or holds a part that is not a non-negative integer; the second counts cells left out beyond the recorded
    `observed` part and, where the sample compared every `SOURCE` cell, cells of that part
    it did not find. A sample bounds the `observed` part from below, so a count inflated
    together with its part is caught only where the sample is whole; the `imputed` part is
    held by the arithmetic alone. A `TARGET` before 0.2.3 left nothing out, so every such
    cell it lacks counts as `observed_missing_in_child`.
  - Failing, each over the sampled cells: `z_mismatch`, `se_mismatch`, `eaf_mismatch` (a
    source-observed cell whose decoded value differs, NaN equal to NaN);
    `observed_marked_imputed`; `observed_missing_in_child`; `missing_became_observed`
    (a source-missing cell observed with `imputed == 0`); `inserted_observed_cells`;
    `imputed_mask_invalid` (an `imputed` value outside 0 and 1; in 0.4.0, an `r2_pred` code
    of 0, or other than 255 on a cell with Z or SE missing);
    `z_se_missingness_mismatch` (a cell, in `SOURCE` or `TARGET`, with only one of Z and SE
    missing); `non_canonical_marker` (a cell, in `SOURCE` or `TARGET` or on an inserted row,
    whose Z or SE holds a NaN other than the plane's canonical one, §15: an invalid state a
    reader refuses, and one `isnan` alone cannot tell from a missing cell — issue #373).

  A nonzero failing
  counter, `parent_rows_unmapped > 0`, an order that is not preserved, and differing Analyses
  each fail the check (`failures` names `parent_rows_unmapped`, `order_not_preserved`,
  `analyses_mismatch`, or the counter). After an axis or Analyses failure the sample is skipped
  (`bands_checked` is 0) and the verdict says why. **A counter for cells nobody inspected is
  `null`, never 0** (issue #375): in a skipped sample `totals`, `max_abs_diff` and
  `bands_by_stratum` are `null` throughout, so no zero in a failed verdict stands in for a
  clean census of an uncompared part. The keys stay, so a record's shape does not say
  whether the sample ran; `bands_checked` is 0 because it counts the chunk-rows read, and
  none were. A `null` tally neither fails a verdict nor passes one: the structural failure
  is what fails it.
- **Exit codes.** `0` pass; `1` the check ran and found a mismatch (the verdict is still
  written, and each failure is named on `stderr`); `2` refused: nothing was checked, so no
  verdict is written and the reason is on `stderr`. Refused are a mixed-layout pair, a layout
  the check does not support (it checks Dense, Hybrid and Ragged pairs), a `SOURCE` that is
  not Observed-Only, a `TARGET` that is not Reference-Completed, a release that cannot be opened,
  a `TARGET` with no `imputed` mask (0.4.0: no `r2_pred`, or one carrying `imputed`), a release
  whose `z` plane and variant axis disagree in length
  or are empty.
- **Hybrid scope.** A Hybrid pair (issue #295) is an Observed-Only Hybrid `SOURCE` and the
  `complete-hybrid` output made from it. Completion changes both components: it completes the
  Dense Component, folds each `SOURCE` Overflow association at a variant the LD panel added to
  the Dense axis into the Dense Component as an observed cell (`imputed == 0`; 0.4.0: code
  255), and rebuilds the
  Overflow on the completed shared axis without it (a **crossover**, issue #99). So the check
  compares the observed view across both components using the release's variant keys.
  - *Axes, exhaustively.* The Dense Components' axes and the shared axes are each mapped as
    above, and every `TARGET` Dense row must be on `TARGET`'s shared axis. Every `SOURCE` Dense
    row must be mapped, but a `SOURCE` shared row need not be. Completion may leave out a shared
    row that no Analysis observes (stores#478), and such a row is **dropped**: it is counted
    (`parent_rows_unmapped`), and the first 1,000 are named (`dropped_cpras` from 0.4.0,
    `dropped_alids` before it). Every Analysis
    is then read, and an association on a dropped row fails the check
    (`all_analyses.associations_on_dropped_rows`).
  - *Every crossover.* `complete-hybrid` records none, so they are derived from the axes: a
    `SOURCE` Overflow association whose key identifies a `TARGET` Dense row. Each must be an observed
    Dense cell, not marked imputed, whose decoded Z, SE and EAF equal the `SOURCE` value encoded
    and decoded with the `TARGET` Dense Component's own codec: Z, then EAF against that row's
    `eaf_baseline`, then SE against that EAF, as the fold writes it. A crossover is coded against
    the Dense Component's baseline, not the Overflow's, so bit-identity with `SOURCE` is not the
    rule; the round trip is exact, and a moved or altered value still differs from it. Every
    crossover is read, so the cost grows with the `TARGET` chunk-rows that hold one.
  - *The Dense Component, sampled.* The chunk-row sample above, over the two Dense Components,
    with the crossover cells on inserted rows set aside for the crossover check: they are the
    only observed, unflagged cells an inserted row may hold.
  - *The Overflow, sampled.* `--n-random` Analyses (all of them when there are fewer), drawn
    with their own `numpy.random.default_rng(--seed)`. Every association of each is matched with
    `TARGET`'s by shared-axis ALID, in both directions, and must have bit-identical decoded Z, SE
    and EAF. `SOURCE` crossovers are left to the crossover check, and `TARGET` associations at a
    Dense variant to `observed_in_both`.
  - *The Overflow, every Analysis.* `TARGET`'s Overflow holds `SOURCE`'s association count less
    that Analysis's crossovers, none of them at a `TARGET` Dense variant and none marked imputed.

  The verdict carries `"layout": "hybrid"`, then `seed`, `n_random`, `source`, `target` and
  `analyses` as above; `analyses.identical` also needs both Overflows to have one offset per
  Analysis.

  | key | meaning |
  |---|---|
  | `components.dense` | the Dense verdict's `axis`, `geometry`, `bands_checked`, `bands_by_stratum`, `bands`, `bands_with_mismatch`, `totals` and `max_abs_diff`, over the Dense Components; `totals.crossover_cells` (informational) counts the crossover cells set aside in the sampled spans |
  | `components.overflow` | `axis` (the shared-axis map, with `child_dense_rows_unshared`, `child_dense_order_preserved` and `dropped_cpras` or `dropped_alids`), `n_parent_associations`, `n_child_associations`, `analyses_checked`, `analyses`, `analyses_with_mismatch`, `totals`, `max_abs_diff`, `all_analyses` |
  | `crossovers` | `n` associations on `rows` Dense rows (null when the comparison was skipped), `totals`, `max_abs_diff` (`TARGET` against the round trip) and `reencoding_max_abs_diff` (the round trip against `SOURCE`; informational) |

  `components.overflow.totals` sums over the sampled Analyses, each side's cells counted as
  the Dense part counts them: `parent_associations`, `crossovers`, `child_associations`,
  `infinite_cells` and `se_out_of_range_left_out` (a `SOURCE` row `TARGET`'s Overflow lacks
  because completion left it out, §12) are informational; `z_mismatch`, `se_mismatch`,
  `eaf_mismatch` (a matched association whose decoded value differs, NaN equal to NaN),
  `observed_missing_in_child` (a `SOURCE` association that `TARGET`'s Overflow lacks),
  `missing_became_observed` (a `TARGET` association that `SOURCE` lacks),
  `z_se_missingness_mismatch` and `non_canonical_marker` fail. `components.overflow.all_analyses`
  covers every Analysis and all fail: `observed_in_both`, `imputed_cells`,
  `associations_on_dropped_rows` (`SOURCE` associations on a dropped shared row, which the
  sampled counters do not count again), and `analyses_count_mismatch` (Analyses whose count
  is not `SOURCE`'s less its crossovers and the rows completion left out, which a `SOURCE`
  before format 0.2.3 is read in full to find).
  `crossovers.totals` counts `infinite_cells` and `se_out_of_range_left_out` (crossovers whose
  SE is above 65,504, which completion did not fold) as informational, and the rest all fail,
  `left_out_but_observed` (such a crossover whose Dense cell is observed and unflagged) among
  them:
  `z_mismatch`, `se_mismatch`, `eaf_mismatch`, `observed_marked_imputed`,
  `observed_missing_in_child`, `z_se_missingness_mismatch` (a crossover cell, in the `SOURCE`
  Overflow or the `TARGET` Dense Component, with only one of Z and SE missing — the Dense part
  cannot see it, because a crossover is set aside there) and `non_canonical_marker` (likewise
  counted on both sides, and here or nowhere, for the same reason).
  The accounting is made twice: for the Dense Component, against its own counts, with the
  crossovers left out among the cells found (`components.dense.se_out_of_range`, its two
  counters in `components.dense.totals`), and for the root, against the root's counts, with
  the Overflow rows left out too (`se_out_of_range`, whose `totals` hold its two counters,
  named `root.` in `failures`).
  `failures` names each nonzero failing counter with the part that counted it
  (`dense.inserted_observed_cells`, `overflow.observed_in_both`, `crossovers.z_mismatch`), and
  `dense.parent_rows_unmapped`, `dense.order_not_preserved`, `overflow.order_not_preserved` (the
  shared axes), `overflow.child_dense_rows_not_on_shared_axis` and `analyses_mismatch`; after
  any of these last the comparison is skipped and every tally in all three parts — each
  `totals`, `all_analyses`, `max_abs_diff`, `reencoding_max_abs_diff` and `bands_by_stratum` —
  is `null`, as is `crossovers.n` and `rows` (issue #375). `dense.bands_checked` and
  `overflow.analyses_checked` are 0, because they count what was read and nothing was. Also
  refused: a Dense Component that is not Dense
  or not in its root's completion state, a `TARGET` Dense Component with no `imputed` mask
  (0.4.0: no `r2_pred`, or one carrying `imputed`), and
  an Overflow that cannot be opened or holds a variant index off its shared axis.

The check does not compare `TARGET`'s `source_release_id` with `SOURCE`'s `release_id`: a wrong
pairing fails the axis or cell checks.

#### Ragged scope

`check-observed-view SOURCE TARGET --seed N --output verdict.json --ld-panel DIR [--ancestry EUR]
[--n-random 1000]` also checks an Observed-Only **Ragged** release `SOURCE` against the
`complete-ragged` output `TARGET` (issue #296). A Ragged release has no grid to sample, and
completion rebuilds the union variant axis, so every comparison is by variant identity (ALID in the 0.3 series, CPRA from 0.4.0). The exit codes, the required `--seed` and the verdict's `seed`, `n_random`,
`source`, `target`, `analyses`, `failures`, `passed` and `seconds` are those of the Dense check.

- **Axis.** The exact `SOURCE` -> `TARGET` variant-key map of the Dense check; an unmapped source
  variant (`parent_rows_unmapped`) or differing Analyses fail the check and skip the sample.
  Order is not required: `axis.order_preserved` is reported, not failed, because the associations
  are compared by variant key.
- **Sample.** Whole Analyses, each compared completely: `--n-random` drawn uniformly with
  `numpy.random.default_rng(--seed)` (a store with fewer is sampled whole), plus the strata
  `non_admitted` (every Analysis the ancestry filter did not admit, up to 100, drawn with
  `default_rng((seed, 1))` beyond that), `largest` (the 5 with most associations), `empty` (up to
  5 with none) and `trait_less` (the first 5 without a Trait position). An Analysis is
  *not admitted* when its `TARGET` `completed_against` is empty (ADR 0028).
- **Per Analysis.** Each source-observed association (Z and SE both present, §15) is in
  `TARGET` with identical decoded Z, SE and EAF (NaN equal to NaN), the same `n` where either
  release has an `n` plane (§15.1; the missing code equal to itself, and a `TARGET` that lost
  or gained the plane holds none of them: `n_mismatch`), and `imputed == 0`
  (0.4.0: code 255); `TARGET` holds no association with Z and SE both present and
  `imputed == 0` (0.4.0: code 255) that `SOURCE` lacks (`target_observed_not_in_source`);
  every `imputed` value is 0 or 1 (0.4.0: every `r2_pred` code valid by §15.1); every imputed
  association lies inside one of the Analysis's **retained regions**
  (`imputed_outside_retained`), and so does every missing association completion added, one no
  source association maps to (`missing_outside_retained`); a non-admitted Analysis holds no
  imputed cell (`imputed_in_non_admitted`). Rows that are neither observed nor imputed (NaN,
  read through each plane's missing marker: panel positions inside a region that completion
  could not fill, or a source's own missing rows) are counted as `nan_rows`; an infinite value
  is not one of them.
- **The Analysis-sorted sequence only.** The check reads each release's Analysis-sorted
  sequence, never its variant-centric index (`ragged/by_variant/`, §11.1), which is a copy of
  the same associations. `validate` holds that copy to the sequence: every row's `n` and mask
  codes (`by_variant.planes`, §20.0) and its `r2_pred` plane's dtype and fill
  (`completion.r2_pred_dtype`). A by-variant `n`, or a by-variant score plane, that differs
  from the sequence's is refused there, by name, and passes this check.
- **Retained regions need the LD panel and the source's region table.** A release's arrays
  hold no region, only block ids and counts in `completion_quality`; the regions are the
  `regions.tsv` `SOURCE`'s manifest declares (section 17), and their rows the panel's.
  The check rebuilds each sampled admitted Analysis's regions as `complete-ragged` chose them,
  by the same call (section 17, ADR 0039 as amended, issue #430), from `SOURCE`'s
  `regions.tsv`: its `cis` and `significant_trans` rows, and, for an Analysis with a Trait
  position and no `cis` row, its Trait position plus or minus the manifest's
  `provenance.completion.cis_window_bp`. A region's rows are the panel variants of the blocks
  it overlaps that lie inside its boundary. `--ld-panel` (the directory `complete-ragged` was
  given) is therefore required for a Ragged pair, and `--ancestry` must equal
  `provenance.completion.ancestry` when given. There is no panel-free fallback. A
  `completion_quality` block the rebuilt regions lack is `quality_blocks_not_in_regions`, so a
  panel other than the one used is noticed. For 0.4.0, the checker verifies the recorded
  LD panel digest and opens the Byte Genome at `provenance.completion.byte_genome`.
  Its verified sequence must agree with both releases. Membership is tested at each
  placed CPRA's canonical position, including indels shifted beyond the panel's original
  block boundaries, as in Ragged completion. The verdict's `regions` names `SOURCE`'s
  `regions.tsv` and its SHA-256, or is `null`. `--ld-panel` for a Dense or Hybrid pair is
  refused.
- **Totals.** `observed_in_source`, `imputed`, `nan_rows`, `regions` (retained
  Analysis-by-block regions), `infinite_cells` (present-but-infinite cells, in `SOURCE` or
  `TARGET`, which never fail the check) and `se_out_of_range_left_out` (`SOURCE` rows whose SE
  is above 65,504 that `TARGET` does not hold, which completion left out, §12) are
  informational. A sampled Analysis is compared whole, so its rows left out are found
  exactly: `se_out_of_range_unaccounted` there also counts recorded ones not found, beside
  `se_out_of_range_miscounted`, both as the Dense check decides them (the verdict's
  `se_out_of_range` record). Failing: `z_mismatch`, `se_mismatch`,
  `eaf_mismatch`, `n_mismatch`, `observed_marked_imputed`, `observed_missing_in_target`,
  `target_observed_not_in_source`, `imputed_outside_retained`, `missing_outside_retained`,
  `imputed_in_non_admitted`,
  `imputed_mask_invalid`, `z_se_missingness_mismatch`, `non_canonical_marker` (a cell, in
  `SOURCE` or `TARGET`, whose Z or SE holds a NaN other than the canonical one: an invalid
  state, not a `nan_rows` row — issue #373), `target_variants_unordered` (an Analysis's
  variant indices not strictly increasing), `quality_blocks_not_in_regions`,
  `se_out_of_range_miscounted` and `se_out_of_range_unaccounted`. `sample` lists
  each checked Analysis with its strata, admission, the ids of its retained `blocks` and counts, and `by_stratum` counts
  them. An unmapped variant or differing Analyses skip the sample: `sample.analyses_checked`
  is 0, and `totals`, `max_abs_diff` and `sample.by_stratum` are `null` throughout rather than
  0, since no cell was inspected (issue #375).
- **Refused (exit 2)**: a mixed-layout pair, a Ragged pair without `--ld-panel`, an LD panel
  with no chromosomes for the ancestry, an ancestry other than the one recorded, a `TARGET`
  completed against an ancestry other than the panel's, a `TARGET` with no completion ancestry
  or `cis_window_bp` recorded, a release that cannot be opened or decoded (a missing array
  group or EAF array included), a `SOURCE` `regions.tsv` `complete-ragged` would refuse, or
  none where `SOURCE`'s Association Coverage is not `cis`, and either `--ld-panel` or
  `--ancestry` for a Dense or Hybrid pair.
- **Residual-coded SE is compared exactly too.** SE is compared for exact equality, as the
  contract in section 12 states, whether it is `float16` or `int8_residual` (owner ruling,
  2026-10-22). Ragged completion used to refit `se_coefficients` over the completed Analysis,
  which re-quantised every observed SE; it now keeps the source's model and holds each observed
  cell exactly (section 6a, ADR 0078, issue #301). On three real Chen 2023 Analyses completed
  with `--cis-window-bp 1000000` against the HGDP+1kGP EUR panel, the refit moved all 135,596
  observed SEs (by a median of 0.09% and at most 0.14%) and the check failed with
  `se_mismatch`; since #301 none moves and the check passes.

### 20.5 Association TSV: building a Dense Store with `build-dense`

`ogdb build-dense OUTPUT --manifest MANIFEST.tsv --store-id ID --release-id ID
--admission-record DIR` builds a Dense Observed-Only Store from a build manifest
(issue #385, ADR 0076). The manifest is the one every builder reads: a row per
Analysis, with `analysis_id`, `source_file`, `stored_effect_scale` and
`original_sd_method`, and optionally the label, Trait Ontology, attribution,
`maf_threshold` and `info_score_threshold` columns. Each row's `source_file` is
that Analysis's **association TSV**, read as `opengwasdb.association-tsv`,
which a row that omits `source_reader_capability` takes. The Store's columns are
the manifest's rows in order.

- An association TSV holds associations only, one Analysis per file. It names
  its columns as `chromosome`/`chrom`/`chr`, `position`/`pos`/`base_pair_location`,
  `effect_allele`/`ea`/`a1`, `other_allele`/`oa`/`a2`/`non_effect_allele`,
  `se`/`standard_error`, `z`/`zscore`/`z_score` or else
  `beta`/`effect`/`effect_size`, and optionally `eaf`/`effect_allele_frequency`,
  `rsid`/`variant_id` and `n`/`sample_size`, the row's own sample size (§8, from #585;
  a non-finite cell is missing, and the manifest's `sample_size_column_exclusion_reason`,
  §7a, says the column is not one). A `.csv` file is comma-delimited; `.gz` is read
  compressed. A header that names a column the manifest owns (an Analysis id,
  label, Trait Ontology, attribution, effect scale, `maf_threshold` or
  `info_score_threshold`) is refused.
- The format declares no reference allele (§5): its effect and other alleles
  need not be REF and ALT.
- A row that cannot be read (a required field missing, a number that is not
  one, equal alleles) refuses the run, naming the row. A row whose identity no
  ALID can spell (§4) is dropped by Association Admission and logged.
- A build whose sources spell one site in different case and name it with
  different rsids is refused, naming the routing key and both rsids (§4,
  issue #379).
- `build-dense` does not lift. Each row's source assembly (`source_assembly`,
  default `--reference-assembly`, which is `GRCh37` unless given) must be the
  assembly the Store records, and a row in another is refused.
- A row whose reader is not `opengwasdb.association-tsv`, a numeric INFO
  threshold (an association carries no imputation score), and an
  `original_sd_method` of `unavailable` are refused; an SD-rescaling method
  divides the Analysis's standard errors by its `original_sd`, as in
  `build-dense-vcf` (§7).
- The Python API's source-fidelity check, `validate_store(store, source=...)`
  (§20.0), takes the same build manifest. It compares each sampled source
  association with the Store after that standardisation, reads a source as the
  build does (a row the build dropped as malformed is not a failure), and
  reports `fidelity.source` for a bare association TSV, which names no Analysis,
  or a manifest with no rows. A source on another assembly has its samples
  lifted through the build's own lift, whatever the join finds, because only
  the chain says which of them a reverse-strand block re-oriented: such a
  sample's z is compared negated, as the build stored it (§5, #284, #486). The
  chain is the one the release records in `provenance.chain_file` (and
  `provenance.chain_sha256`, where recorded): a given chain with another label
  or other bytes is refused, and with none given the recorded one is used if it
  is pyliftover's built-in hg19→hg38 chain or a file on disk at the recorded
  path (matching its sha256, where recorded); otherwise the check is refused,
  naming the recorded chain and asking for one. A sample the release holds by
  `source_alid` where that chain places it nowhere, or on another row, fails
  the check, naming the chain.

### 20.6 Extracting a completed release's observed view

`opengwasdb extract-observed SOURCE DEST --byte-genome GENOME --dbsnp TABLE [--release-id ID]
[--n-workers N]` ([ADR 0126](../adr/0126-a-completed-release-gives-back-its-observed-view.md))
writes the observed associations of a Reference-Completed 0.4.0 Dense or Hybrid release as an
Observed-Only release, to be completed again without a build from the study files. `SOURCE` is
only read; `DEST` must not exist, and a failure leaves nothing there. A Ragged, Observed-Only
or pre-0.4.0 `SOURCE` is refused.

- **Observed** means a `z` that is not the missing code and an `r2_pred` of 255 (§15.1). An
  observed cell keeps its stored codes in every plane, the `n` grid and the exact-value tables
  included. Any other cell of a kept row holds each plane's missing marker.
- **Axis.** A row stays if an Analysis observes it, in either component of a Hybrid, in the
  source's order. Its `source_cpra` is kept, and its rsid is looked up again in `TABLE`.
- **Hybrid.** The Dense Component holds its observed cells, crossovers included. The Overflow's
  codes, offsets and tables are the source's; its `variant_index` and `dense_to_shared` name
  the kept rows.
- **Not carried:** `r2_pred`, `on_panel`, `eaf_reference`, Clumps, `rho`, Indexed Variant
  Subsets, `provenance.completion`, `provenance.source_release_id` and the completion columns
  of `analyses.tsv` (§7a). `n_missing_se_out_of_range` no longer counts the fills left missing.
- **Rebuilt:** Top-Hit Indexes and counts, the By-Variant Index and `observed_maf_floor`.
- `provenance.extracted_from` holds the `release_id` and `created_at` of the release extracted
  and the `opengwasdb_version` that did it. It is optional, and no reader needs it.

An array `SOURCE` holds that this section does not name is refused by name. The view is proved
with `check-observed-view DEST SOURCE` (§20.4).

## 21. Compatibility

`format_version` describes compatibility of the store representation. It does not describe biological data release version or source publication version. The **package version and `format_version` are independent**: a package release may change neither, one, or both. Which package reads and writes which format is recorded in the package's `CHANGELOG.md` compatibility table.

`format_version` is semantic versioning — `MAJOR.MINOR.PATCH`, three non-negative integers. A release whose `format_version` is not of that shape MUST be rejected (ADR 0041). That includes every pre-reset version (`0.1`, `1.0`, `2.0`, `3.0`), which a reader MUST refuse with an instruction to rebuild rather than any attempt to decode.

**The leftmost non-zero component carries an incompatible change.** Below `1.0.0` a format declares itself unsettled, so it is `MINOR` that breaks compatibility and `PATCH` that does not; from `1.0.0` it is `MAJOR`, and `MINOR` joins the compatible remainder. The components left of and including the breaking one are a release's **series**.

### 21.0 Before 1.0, a metadata or vocabulary change is applied in place

A format below `1.0.0` declares itself unsettled. Before then, a change to a
**manifest vocabulary or required metadata** — a value added, renamed or
re-spelled in a required field, with no array, encoding or required entry
touched — is applied by **editing the existing Stores' metadata in place**, as
one coherent step across this package, `opengwasdb-stores` and every published
Store. Such a change:

- **does not move `format_version`**;
- MUST be recorded in `CHANGELOG.md`, naming the old and new value, so a reader
  of an old Store knows what it will now be reported as;
- MAY leave an older package unable to read a release written after it, because
  a closed vocabulary is refused by name rather than guessed at (§21.2). Below
  `1.0.0` that refusal is the accepted consequence of one coherent vocabulary,
  not a compatibility break in the sense of §21.1 — which is why the in-place
  edit, not a version bump and a rebuild, is the migration.

This rule exists because the alternative was tried first: ADR 0064 §5 required
the rename of `association_coverage`'s `full` to `gwas` without a version bump,
and had to justify it against §21.1 and §21.2's "MUST accept". The owner's
decision of 23 Oct 2026 is that one vocabulary across all three repositories is
worth more than an old package reading a new release, and that this rule is
what says so. From `1.0.0` the usual rule returns: a vocabulary change is
incompatible and moves the series (§21.1), because a released format is a
contract with readers outside this project.

An in-place metadata edit still follows §21.4: it is a **Provenance Amendment**
only when it touches `provenance`; a change to a required field is a recorded,
reviewed edit of the release's `manifest.json`, made as part of the same
coherent step, and every edited Store is re-validated afterwards.

This rule changes values already in published Stores. It is not the rule for a new
`provenance` block that records how a release was made (§21.1): that block appears only
in releases written from then on, edits no existing Store, and moves no `format_version`
at any version, before or after `1.0.0`.

### 21.1 What breaks compatibility, and what does not

The distinction is defined by **what a reader that does not know about the change would do**, not by the size of the change:

- **Incompatible** (moves the series) — a reader that does not know about the change would *misinterpret* the store: the encoding of an existing array changes; a required entry is removed, renamed, or restructured; the meaning of an existing field changes while its name and type do not. **Before `1.0.0`, a change confined to a controlled vocabulary is the §21.0 exception**: it is applied by editing existing Stores' metadata in place and does not move the version.
- **Compatible** (moves the remainder) — a reader that does not know about the change still reads correctly everything it already knew, and the new thing is discoverable through the manifest: a new optional array, index, or sidecar; a new `analyses.tsv` column; a new `provenance` block that a reader interprets. **A `provenance` block that only records how a release was made is compatible and moves nothing** (below).

| change | bump (at `0.x.y`) |
|---|---|
| a new optional array (e.g. `eaf`, ADR 0036) | patch |
| a new `analyses.tsv` column | patch |
| a new optional, manifest-declared sidecar (`regions.tsv`, 0.2.1, issue #430, or the Hybrid collision record, 0.3.1, issue #522) | patch |
| an indel's ALID spelt reference first, its statistic signed for that allele (0.2.2, issue #381, ADR 0079) | patch |
| `analyses.tsv`'s `n_missing_se_out_of_range`, and no SE above 65,504 stored (0.2.3, issue #338, ADR 0068) | patch |
| the Clumps of the 5e-8 tier, with `n_loci_5e8` and `n_unclumped_5e8` (§18.1, ADR 0106, issue #417) | none: derived and rebuildable, below |
| `analyses.tsv`'s `observed_maf_floor` on a 0.4.0 Observed-Only release (§7a, §12.2, issue #568) | none: derived and rebuildable, below |
| a `provenance` block that only records how a release was made: `converted_from` (issue #492, ADR 0105) and `lineage` (§2b, ADR 0112) | none: a record of how a release was made, below |
| a required column removed or renamed (ADR 0034) | **minor** |
| the encoding of `z`, `se` or `eaf` changes (ADR 0037) | **minor** |
| the fixed-width ALID index replaced by the variable-length ALID sidecar (0.3.0, issue #467, ADR 0105) | **minor** |
| the position sidecar required (0.3.0, issue #468, ADR 0105 §6) | **minor** |
| `variant_offsets.npy` removed, and no query reading the Variant Table (0.3.0, issue #469, ADR 0105 §7) | **minor** |
| the `source_alid` sidecar required (0.3.0, issue #470, ADR 0105 §8) | **minor** |
| `index.sqlite`'s `metadata` and `variant_aliases`, an Observed-Only release's `index.sqlite`, and the Top-Hit tiers' `abs_z` and `p_value` removed (0.3.0, issue #471, ADR 0102) | **minor** |
| a Hybrid Dense Component's own Variant Table and `.tbi`, ALID, position and rsID indexes, `analyses.tsv` and `overview.html` removed: it reads the shared ones through `dense_to_shared.npy` (0.3.0, issue #472, ADR 0102 §4) | **minor** |
| every key a CPRA, REF:ALT normalised on GRCh38, and every statistic and EAF signed for ALT, with `cpra_normal_form`, `provenance.reference_sequence` and `provenance.admission` required (0.4.0, issue #517, ADR 0108) | **minor** |
| the ALID-named columns and sidecar files renamed to CPRA, and the Variant Table's `effect_allele`/`other_allele` to `ref`/`alt` (0.4.0, issue #517; §21.5) | **minor** |
| dbSNP's integer rsid index and the alias index in place of the 24-byte rsid index (0.4.0, issue #524) | **minor** |

An **Indexed Variant Subset** (§10b, ADR 0061) is not one of those compatible
additions: it is a rebuildable, non-authoritative acceleration artifact that can
be deleted without changing any existing query answer, so it may be added or
removed in place and does not move `format_version`. That narrows ADR 0038 and
ADR 0041, whose "optional array, index, or sidecar" means optional content a
reader may need to interpret authoritative data.

The **Clumps** of the 5e-8 tier (§18.1, ADR 0106 §9) are close to that class: the
release's own tier clumped by a named LD Store, which a query reproduces row for
row by clumping on the fly, so deleting them with their manifest entry and their
two `analyses.tsv` columns changes no other answer. They differ from a subset in
needing that LD Store to rebuild, which is why its identity is recorded, and in
carrying Analytical Metadata, which §21.4 admits in place. They are an optional
component of 0.3.0, discovered by the manifest's `clumps` entry (§2), added in place
to a 0.3.0 release, and they do not move `format_version`: a clumped and an
unclumped 0.3.0 release are both 0.3.0. No earlier format carries them. A package
that knows 0.3.0 and nothing of them reads every association and column it knew,
correctly, and ignores the entry and the two columns (ADR 0034's superset rule). Its
`validate` passes them unjudged, since the closed envelope (§1) judges only a
release's top-level entries and the Top-Hit rules only the tier arrays they name. Its
completion writes a release without them (§18.1), which the Store Release Build
clumps again. ADR 0106 §9 gives the evidence, and the cost of a 0.3.1 instead
(`docs/store-format-compatibility.md`).

The **Observed MAF Floor** column, `observed_maf_floor` (§7a, §12.2, #568), is of that
class too: derived from the release's own stored frequencies, by the owner every completion
derives it with when the column is absent, so deleting it changes no answer. A completion of
a 0.4.0 release without it derives the same floors and writes the same release (tested per
layout); a 0.4.0 release with it and one without are both 0.4.0. A package that knows 0.4.0
and nothing of it does not ignore the column: it reads every column it knew and carries this
one as one more (ADR 0034's superset rule), so the pinned ogquery's `analyses_table()`,
which returns every `analyses.tsv` column, shows it. Nothing else it answers moves: no
association value is read differently, its `validate` passes the column unjudged, and its
completion derives the floors from the stored frequencies, as it always did, so for a
correct floor it writes the same completed release, which carries no such column (§7a). A
0.4.1 would buy no reader anything and would make every 0.4.0 reader, ogquery's included,
meet a version it does not know.

**A record of how a release was made** is a `provenance` block that no reader needs to
decode an array or answer a query, and that only says how the release came to be: from
which release, by which tool, with which recorded deviations. It is a compatible change
that **does not move `format_version`**. A package that does not know the block reads
every value it knew, correctly, and carries or ignores the block as opaque `provenance`.
Its `validate` judges the release as it judges any other, since no rule it has reads the
block and the closed envelope (§1) judges only top-level entries. The package that writes
the block may judge it: `converted_from` has its own rule and lowers the rules it names to
warnings (`validation/rules/release.py:545–552`), so an older package's `validate` can be
stricter on such a release, never laxer. Its completion treats
the release as it would without the block. Moving the remainder would buy nothing a reader
lacks. It would make every older package's `validate` fail the release wherever a
component is tied to one version: the Clumps' rule, for one, fails a clumped 0.3.1 release. There are two instances: `provenance.converted_from` (issue #492, ADR 0105),
written on 0.3.0 with no move, and `provenance.lineage` (§2b, ADR 0112 §9). A block that a
reader must interpret to read the release correctly is not this class, and still moves the
remainder. This narrows ADR 0038 §1's "a new `provenance` block", as the subset paragraph
above narrows its "optional array, index, or sidecar" (the orchestrator's ruling on #520,
28 Nov 2026).

### 21.2 Reader obligations

For a release at `M.m.p`, a reader that fully understands that release series up to remainder `k`:

| condition | behaviour |
|---|---|
| series unknown | MUST reject |
| series known, remainder `<= k` | MUST accept |
| series known, remainder `> k` | MUST accept, and SHOULD warn |
| not `MAJOR.MINOR.PATCH` | MUST reject |

Accepting a newer remainder follows from the definition of a compatible change: if an older reader could not read it correctly, the change was incompatible and was classified wrong. The warning is what makes such a misclassification visible instead of silently returning partial data.

This build reads four series, `0.1` (Zarr v2, readable but no longer written), `0.2` (Zarr v3 with sharding, §10a, what every builder wrote from #247 to #467), `0.3` (what every builder and completion wrote from epic #450, #467-#472, and still writes for a 0.3-series source, `0.3.0` and `0.3.1`), and `0.4` (what every builder and completion writes with `--byte-genome` and `--dbsnp` since epic #525, read through ogquery's 0.4.0 reader). The 0.2 series has four releases, `0.2.0`, `0.2.1`, `0.2.2` and `0.2.3` (§21.3), and `0.1.0` is the only 0.1 release; another remainder in either series is a decision, not an accident. A 0.2 release is a different physical layout, not a different decoding: a reader decodes a 0.2 plane exactly as §6a says and gets the same values as the 0.1 release it was converted from.

`0.2.2` moves the remainder, not the series. A reader that knows only `0.2.0` or `0.2.1` reads a `0.2.2` release's data as written — an ALID is a string it looks up as given, and a statistic is signed for the ALID's `A1` in all three — and warns that the release is newer. What such a reader does not know is how a `0.2.2` builder spells an indel: a completion run by it would spell its panel's indels sorted, beside the release's reference-first deletions. Only a build that knows `0.2.2` completes one. Nor does it know which stamp a `0.2.2` release's features give: package 0.9.0's `validate` fails every `0.2.2` release with one error, `release is stamped 0.2.2, but a release carrying no region table is 0.2.0` (`… carrying regions.tsv is 0.2.1` with the table). The remedy is to upgrade the package, never to re-stamp the release: re-stamped, it passes 0.9.0's `validate`, and 0.9.0 completes it. So this build does not judge the stamp of a release newer than every version it writes: `manifest.format_stamp` warns that the package must be upgraded (§20).

`0.3.0` moves the series. A 0.2 reader looks up an ALID in `variant_alid_bytes.npy`, which a 0.3.0 release does not carry: it would find no ALID index, and answer every ALID lookup from a scan, or not at all, while the release read as one it fully understood. So a package without the 0.3 series refuses a 0.3.0 release by name, as ADR 0041 requires (`… declares format_version='0.3.0', a release series this build does not implement`); a 0.3 reader reads a 0.2 release's fixed-width pair as before.

`0.3.1` adds the Hybrid collision record as a compatible remainder. The record informs
later splices. The released Store Reader (ogquery 0.10), which knows the 0.3 series to
`0.3.0`, reads a `0.3.1` release's existing values and names as written and warns that it
is newer. This package's validator and writers know `0.3.1` and handle the record and its
sidecars.

`0.4.0` moves the series (*introduced in 0.4.0*; issue #517, ADR 0108 §8–§9). **A 0.3
reader refuses a 0.4.0 release, because reading it would be a silent sign error.** A
0.4.0 statistic is signed for ALT; a 0.3 reader signs for the key's first allele, which
in a CPRA is REF. About half of every Store's SNVs keep their key string when rebuilt
(those whose REF sorts first) and every reference-first indel keeps its, so a 0.3 reader
would find them by the same string and read every one of their statistics negated, with
nothing to show it. It would also find no ALID sidecar. So a package without the 0.4
series refuses a 0.4.0 release by name (`… declares format_version='0.4.0', a release
series this build does not implement`), as the 0.3 series is refused by a 0.2 package.

**The join guard: a 0.4 reader reads three forms, and refuses to join two.** A package
that knows 0.4.0 also reads the 0.3 and 0.2 series, so one process can hold a 0.3 release
and a 0.4.0 one, and a join of the two on the key string matches an SNV whose REF sorts
first and mis-signs it. The guard is ogquery's, so every reader has it (ADR 0108 §9):

- **The form.** `ogquery.format.cpra_normal_form(manifest)` returns a release's
  `CpraNormalForm` (`alleles`, `signed_for`, `indels`, `sequence`): a 0.4.0 release's is
  its manifest entry (§2), and a release without one has a form derived from its stamp:
  0.2.2 to 0.3.0, `alleles` `snv_sorted_indel_reference_first`, `signed_for` `a1`,
  `indels` `as_spelt`, and `sequence` `None`, since a stamp names no sequence (a derived
  form is a Python value, never written to a manifest); before 0.2.2, and a converted release whose
  `provenance.converted_from.deviations` lists `variant_table.indel_order`, `alleles`
  `sorted`, the rest alike. That one function is the only place the stamp is read for it.
  `StoreRelease.cpra_normal_form`, the LD Store reader (#462) and every `Associations`
  answer expose it.
- **A join requires one form.** `ogquery.format.require_joinable(a, b)` raises
  `CpraNormalFormMismatch` when two forms differ, naming both releases, both forms and the
  remedy, a rebuild of the older; there is no override. Every join the package makes calls
  it before comparing a key: Reference Completion against its panel and indel-reference
  tables, clumping (`opengwasdb.clumps.open_ld_stores`), the source-fidelity check, a
  Variant Reference read from a Store Variant Table, and any ogquery query over two
  releases.
- **Opening two forms warns.** `open_release` and the LD Store's open record each opened
  release's form in a process-wide registry. Opening one whose form differs from one
  already open issues `MixedCpraNormalForms`, a `UserWarning` subclass sent through
  `warnings.warn` and the log, naming both releases and both forms, once per pair of
  forms. It warns rather than refuses, because opening two releases is not a join
  (`validate` over many Stores, the catalogue generators of `opengwasdb-stores`). A
  caller that joins makes it an error with `warnings.simplefilter("error",
  MixedCpraNormalForms)`; `ogdb`'s commands that open more than one release do.
- **Refused at open.** A 0.4.0 release without `cpra_normal_form`, or with any value
  other than §2's, is refused when it is opened, as a value outside a controlled
  vocabulary is.

`0.2.3` moves the remainder too. A reader that knows only `0.2.2` reads a `0.2.3` release's data as written: an association the release left out for an SE above 65,504 is a missing cell or an absent row, as any other is, and `n_missing_se_out_of_range` is a column it does not know, which it ignores (ADR 0034's superset rule). What it does not know is that such a release holds no SE above 65,504 and that its `analyses.tsv` counts the ones it left out; a completion run by it would carry `+inf` through and not count it, so only a build that knows `0.2.3` completes one. It warns that the release is newer.

A reader meeting a feature it does not implement — an encoding kind, an index type, or a value in a controlled vocabulary it does not know — MUST reject the release rather than guess or fall back. Before `1.0.0` that refusal is exactly what a §21.0 vocabulary change produces in an older package: the "MUST accept a newer remainder" rows above govern a release whose *content* a reader understands, and §21.0 is the pre-release substitute for the version bump those rows would otherwise require.

Future format versions may add fields, arrays, or indexes, but MUST preserve explicit manifest-based feature discovery.

### 21.3 Writing

**A build stamps each release the lowest `format_version` whose features it uses**, and reads every series it implements (the owner's decision of 2026-11-11, issue #430, amending ADR 0038 §3). Within the 0.2 series the releases are written by the same encoders, so a 0.2.0 release is a 0.2.1 release without its optional file, and the lowest version is the true one: a reader that knows only 0.2.0 reads every release that uses nothing newer without a warning, and is warned (§21.2) by exactly the releases that hold something it does not know. One function decides the stamp (`format_version_for`), and every writer stamps by it: the builders, Reference Completion, the converter. A release stamped other than its features give disagrees with itself; `validate` fails it and completion refuses it. A release newer than every version a build writes is not judged by that build's rule, which is a later package's to state: `validate` warns that the package must be upgraded, and completion refuses the release as a format it cannot write (§21.2). There is no facility for writing an older format: a store that needs to be in an older format already exists in that format.

| `format_version` | adds | stamped on |
|---|---|---|
| `0.1.0` | the reset (ADR 0041): Zarr v2 | no release this build writes |
| `0.2.0` | Zarr v3 with sharding (§10a, ADR 0057) | a release this build converts from `0.1.0`, which carries no `regions.tsv` and sorts its indels |
| `0.2.1` | a Ragged release's optional `regions.tsv`, declared by the manifest's `regions` entry (§1, §2, §17; issue #430) | no release this build writes: package 0.9.0's, for a Ragged release carrying one |
| `0.2.2` | an indel's ALID spelt reference first (§4, ADR 0079; issue #381), `regions.tsv` still optional | no release this build writes: package 0.11's, and earlier builds since #381 |
| `0.2.3` | `analyses.tsv`'s `n_missing_se_out_of_range` on every row, and no association whose SE is above 65,504 (§7a, §15; ADR 0068, issue #338), on 0.2.2's features | no release this build writes: every build and completion from #338 to #467 |
| `0.4.0` | every key a CPRA (§4.0) and every statistic and EAF signed for ALT (§5, §9); `cpra_normal_form`, `provenance.reference_sequence` and `provenance.admission` (§2); the CPRA and `source_cpra` sidecars in place of the ALID and `source_alid` ones, and the Variant Table's `ref`, `alt`, `cpra` and `source_cpra` columns (§21.5); dbSNP's rsid and alias indexes (#524); on 0.3.0's features otherwise (issue #517, ADR 0108; epic #525) | every build and Reference Completion given `--byte-genome` and `--dbsnp` (epic #525), and `splice-release` of a 0.4.0 Hybrid (ADR 0112 §11) |
| `0.3.1` | the Hybrid collision record declared by `provenance.build_inputs.source_alid_collisions` (§2c; ADR 0112 §9, issue #522) | a Hybrid root carrying a collision record |
| `0.3.0` | the variable-length ALID sidecar in place of the fixed-width ALID index (§4; ADR 0105, issue #467), the position sidecar a range is answered from (§4; ADR 0105 §6, issue #468), and no `variant_offsets.npy`: no query reads the Variant Table (§4; ADR 0105 §7, issue #469), the `source_alid` sidecar (§4; ADR 0105 §8, issue #470), on 0.2.3's features; `index.sqlite` only beside `completion_quality`, and no `metadata`, `variant_aliases`, or tier `abs_z` and `p_value` (§1, §18; ADR 0102, issue #471); a Hybrid Dense Component without its own copy of the shared variants and Analyses, read through `dense_to_shared.npy` (§16; ADR 0102 §4, issue #472) | every release this build builds, completes or rewrites from `0.2.3` (§21.4) |

A package before 0.2.1 reads a 0.2.1 release, warned that it is newer than it fully understands (§21.2), and ignores the `regions` entry; its `validate` refuses `regions.tsv` as an entry outside the envelope, and its completion refuses the release, whose format it reads but cannot write (§21.4), so it cannot complete one outside its regions or drop its table (`docs/store-format-compatibility.md`). A package before 0.2.2 reads a 0.2.2 release the same way, warned, and its completion refuses it too, so it cannot spell its panel's indels sorted beside the release's reference-first ones. Package 0.9.0's `validate` also fails a 0.2.2 release, on its stamp rule (§21.2): upgrade the package, do not re-stamp the release. A package before 0.2.3 reads a 0.2.3 release, warned, and its completion refuses it. Its `validate` does not judge the newer stamp: packages 0.10.0 to 0.12.0 warn that the package must be upgraded (§21.2), and 0.9.0, whose stamp rule judges every 0.2 release, fails it, as it fails a 0.2.2 one (`docs/store-format-compatibility.md`). The remedy is again to upgrade, not to re-stamp.

**Since epic #525**, every builder and Reference Completion given the reference inputs writes `0.4.0` (ADR 0108
§8), as does a splice of a 0.4.0 Hybrid (ADR 0112 §11), and nothing else: **a Store reaches 0.4.0
only by a rebuild from its sources.** A
respelt key moves a row, a re-signed row's every statistic changes, and two spellings
that meet become one row, which Association Admission must judge per Analysis from the
source rows; no rewrite can do that from a 0.3 release. `ogdb rewrite-release` and the
converter keep writing `0.3.0` and `0.2.0`, and refuse to write `0.4.0`. Which sources a
0.4 package's Reference Completion completes is §21.4's. `format_version_for` stamps 0.4.0 exactly when the release's keys
are CPRAs and its statistics ALT-signed, and refuses to stamp a release with one and not
the other.

**Since #522** (owner ruling, 30 Nov 2026), the Hybrid builder stamps 0.3.1 on its root,
Reference Completion carries that stamp with the record, and splice stamps 0.3.1 if it
writes a record. A drop of a 0.3.0 Hybrid preserves 0.3.0. A 0.3.0 SOURCE can take a
0.3.1 Increment pinned to it (ADR 0112 §11). The Stores runtime probe
`CURRENT_FORMAT_VERSION` is the source-build format, 0.4.0 since epic #525, and the
engine's `WRITTEN_FORMAT_VERSIONS` includes 0.3.1.

**From #467**, every builder and Reference Completion write `0.3.0` (until #522 at a Hybrid root): `write_variant_axis`, which every build and completion path calls, writes the ALID sidecar and, since #468 and #470, the position and `source_alid` sidecars, so a completion of a `0.2.2` or `0.2.3` source is `0.3.0` too. 0.3.0 carries every feature of 0.2.3, so a release with the sidecar whose indels are sorted, or whose `analyses.tsv` does not count what it left out, is no version, and `format_version_for` refuses to stamp one. The converter still writes `0.2.0`, and copies its source's fixed-width pair. A release newer than this build writes *in its series* (a `0.2.4` one) is still not judged by its stamp rule (§21.2).

**From #338 to #467**, every builder and Reference Completion wrote `0.2.3`: 0.2.3 is 0.2.2 with the count, so a release is stamped it exactly when its indels are spelt reference first, and a completion of a `0.2.2` source is stamped `0.2.3` -- it carries every feature its source has, and adds the count, which it records for every Analysis (§12). The converter is unchanged: its copy of a `0.1.0` source sorts its indels, so it is `0.2.0`, whose `analyses.tsv` need not carry the count, and it carries none. It refuses a source holding an SE above 65,504, naming each Analysis and array, because it copies stored codes and cannot leave an association out (§21.4).

**From #381 to #338**, every builder and Reference Completion wrote `0.2.2` (`CURRENT_FORMAT_VERSION` for a release without `regions.tsv`). The converter (§21.4) stamps by the same rule from a `SOURCE_FORMAT_VERSION = "0.1.0"` release: it copies the source's stored codes and ALIDs, and a `0.1.0` release carries no `regions.tsv` and sorts an indel's alleles without saying which is the reference, so its copy is honestly `0.2.0`. From #247 to #381 a built and a converted release both declared `0.2.0`, which is what let #249 check their identity; they now differ in their indel ALIDs and in `format_version`, and carry the same layout. `0.1.0` stays readable; deleting the v2 reader is a later decision (ADR 0057). Because completion writes into its source's arrays and keeps its `format_version`, a `0.1.0`, `0.2.0` or `0.2.1` source cannot be Reference-Completed by this build: completing one would add panel ALIDs spelt by §4 beside its own deletions spelt like insertions, and nothing in it says which of its indels are deletions. **The one executable order is to rebuild the release, with its region table where it has one, and complete the rebuilt one.** Completion refuses such a source and says so. A completed release carries every feature its source has, so it keeps its source's version, and adds the count (above).

### 21.4 I have an old store — now what?

Store Releases are immutable. Reference Completion, re-indexing and migration all produce a **new release**. Anything that changes association data or Analytical Metadata derives a new release, with exactly two exceptions below (the third and the fourth). These, and only these, are made in an existing release in place, keeping its `release_id`, and the release is re-validated afterwards:

- a **Provenance Amendment**: folding additional facts into an existing release's
  `provenance` dict, including a format migration recording what it did to that
  release. It touches no association data and no Analytical Metadata;
- before `1.0.0`, §21.0's coherent vocabulary sweep: a change of spelling in a
  required manifest field, applied by editing the existing Stores' metadata, not
  by deriving or rebuilding them. It touches no association data and no
  Analytical Metadata;
- **a derived, rebuildable component and the count columns derived from it,
  recomputable from the Store and a named LD Store** (ADR 0106 §10, on the
  owner's plan of 23 Nov 2026 on #62, narrowing ADR 0038 §4–§5 and widening ADR
  0061). That is the Clumps of the 5e-8 tier (§18.1), with `n_loci_5e8` and
  `n_unclumped_5e8`, which are Analytical Metadata. They are added to a 0.3.0 or 0.3.1
  release beside every existing value and change none, its `format_version`
  included (§21.1). They are written by one step with the manifest's `clumps` entry
  last, and are replaced whole when the step runs again. An
  Indexed Variant Subset (§10b, ADR 0061) is added in place too; it is
  non-authoritative and carries no Analytical Metadata (§21.1). So is a Rho Matrix (ADR
  0025): `data.zarr/rho` of a Dense release, or `dense/data.zarr/rho` of a Hybrid
  release's Dense Component (#496), replaced whole when `build-dense-rho` runs again.
  It is nuisance metadata recomputable from the Store, carries no Analytical Metadata,
  and changes no association, `format_version` included;
- **the Top-Hit Counts set to what the release's own stored tiers count** (ADR 0107,
  #509; the owner's ruling of 26 Nov 2026). `n_loci_5e8` and `n_unclumped_5e8` stay
  beside them, unchanged. `opengwasdb recount-top-hits STORE` recounts
  `n_hits_5e8`, `n_hits_5e6` and `n_hits_5e4` from the tiers in every `analyses.tsv`
  the release carries: a 0.2 Hybrid's Dense Component's own first, then the root's,
  which counts both components (`top_hits.counted_components`, the rule's owner too).
  Each row is matched to its tier slot by `analysis_index`, as the rule matches it,
  and the table keeps its row order. It reads every table and tier before it writes,
  and refuses (exit 1, naming the table or component, nothing written) a counted
  component with no Top-Hit Index, a missing tier, a tier whose offsets are malformed
  or that counts a different number of Analyses from its table, an `analysis_index`
  that is not 0 to n-1 each once, and a table without the three columns. It writes
  only a table whose counts change, as `clump` writes its columns (every other value
  as read, the file replaced atomically). Then it regenerates each table's
  `overview.html`, where the release carries one, if it differs from what the table
  renders, written atomically like every `overview.html`. So a run killed between a
  table and its page is completed by the next one, which finds the counts right and
  the page stale. It prints one JSON object: `store`, `seconds`, `tables` (each with
  `table`, `analyses`, `analyses_changed` and `changed` per column), `written` (the
  tables written) and `overviews_written`. A release whose counts and pages are right
  is untouched. No association, tier, other column, `release_id` or `format_version`
  changes.

1. **Rebuild** — the default. Sources are retained and builds are reproducible, and a rebuild also picks up every build-time fix since the store was made.
2. **Migrate** — where a mechanical transformation is sufficient and a rebuild is disproportionate. `ogdb rewrite-release SOURCE DESTINATION` (`opengwasdb.store.rewrite`, issue #467) derives a new `0.3.0` release from a `0.2.3` one: it copies the source (by reflink where the filesystem can), runs its named steps on the copy — #467's writes the ALID sidecar from the Variant Table and drops the fixed-width pair; #468's writes the position sidecar from the same table; #471's drop `index.sqlite`'s `metadata` and `variant_aliases` (an Observed-Only release then has no `index.sqlite`; a Reference-Completed one keeps `completion_quality`) and every tier's `abs_z` and `p_value`, which the copy leaves out rather than copying to delete, and refuse, before anything is written, a source whose `index.sqlite` holds a table 0.3.0 neither keeps nor drops, whose `variant_aliases` names an rsID its rsID index lacks, whose `dense` blob disagrees with its manifest, which is Reference-Completed with no `completion_quality`, or which has a tier storing one of `abs_z` and `p_value` without the other, storing values its `z` does not imply, or described by a consolidated-metadata record; #469's leaves `variant_offsets.npy` out of the copy and drops the Dense provenance's `row_offsets` that names it (the `dense` blob that also named it goes with `metadata`), refusing unless the ALID, position and `source_alid` sidecars count the rows the offsets did; #470's writes the `source_alid` sidecar from the table's `source_alid` column, each row's state from comparing it with the row's ALID, state 0 on every row of a table written before that column, and refuses unless the sidecar read back gives every row the table's state and text; on a 0.3.0 Hybrid it writes the root's alone, which the Dense Component's rows are answered from; #472's leaves a Hybrid Dense Component's own Variant Table, `.tbi`, ALID index, rsID index, `variant_offsets.npy`, `analyses.tsv` and `overview.html` out of the copy (the earlier steps write it no sidecar), refusing, before anything is written, unless `dense_to_shared.npy` names one shared row for each of its rows, in range and strictly ascending, holding that row's ALID; it does not compare the two copies' rsID or `source_alid` columns, as the shared table, which every query reads, kept what a completed release's Dense copy lost (#481); the `indexed_subsets` step records the new `release_id` and `format_version` in each Indexed Variant Subset the release carries, as it holds the same cells of the rewritten release (§10b, ADR 0061), and refuses a source whose subset already names another release — and stamps every manifest `0.3.0` with a fresh `release_id` and `created_at`, `store_id` kept, and a `format_rewrite` provenance block naming the source `release_id`, the steps, and the range probes the release could not pose (`range_questions_not_posed`, which the log line also names). Before it publishes, it asks the source and the staged copy the same deterministic set of questions (`opengwasdb.store.query_digests`: each Analysis, PheWAS and lookups of variants spread over the axis, a range, the top hits at five thresholds, Observed-Only and not, the ALID probes: the release's longest ALIDs and one at each of 23, 24, 25, 32 and 33 bytes, and the range probes: ranges at the first and last variant, either side of a chromosome boundary, between two variants, on a chromosome the release lacks, and on a position several variants share, the misses: rsIDs no release names, by PheWAS and inside a lookup, and each Indexed Variant Subset's answer for the spread Analyses) and refuses on any difference in any array of any answer; #467's step also refuses unless every ALID it wrote resolves to its own row, #468's unless the sidecar places every row where the table does, and the table steps unless the table holds the rows the source's offsets count; then it validates the copy and publishes by rename only if it is clean. It never writes its source, refuses a destination that exists or lies inside the source, and, without `--convert-legacy`, refuses every source but `0.2.3`: 0.3.0 keeps 0.2.3's reference-first indels and its count of associations left out for an SE above 65,504, which an earlier release lacks and no rewrite can add, so such a release is rebuilt. **Behind `--convert-legacy`, with `--lifted` or `--not-lifted`, a `0.2.0`, `0.2.1` or `0.2.2` Dense release is converted instead** (issue #492, ADR 0105 "25 Nov 2026 (#492)"; the owner, 25 Nov 2026: the priority Stores are converted first with recorded deviations and rebuilt from source later). A `0.2.3` source is refused under the flag, and so is a Ragged or Hybrid one. `--n-workers` sizes the final validation as it sizes `validate`'s. Three steps join the rewrite's: `se_out_of_range` gives every cell whose SE decodes above 65,504, `+inf` included, the missing codes in the grid and every Indexed Variant Subset, removes its side-table entries and its row from every tier, writes `n_missing_se_out_of_range` and recounts `n_hits_*`; `own_source_alid`, on `--not-lifted`, names each row a cell is observed in by its own ALID (state 1) and a row completion added from the panel by none, refusing unless those rows number the completion's `n_variants_new`, and refusing a table that already names another ALID; `completion_quality_missing` counts each masked cell on a panel row as missing in the one `completion_quality` block that holds it. A completion's fill above 65,504, and a masked panel cell no one block holds, are refused. What cannot be fixed is recorded in `provenance.converted_from` (`source_format_version`, `source_release_id`, `engine`, `deviations` by §20.0 rule name, `lifted` and `lifted_decided_by`, the masked count): `variant_table.indel_order` for a source before `0.2.2`, whose indels are carried as spelt; `variant_table.source_alid` for `--lifted`, whose rows keep state 0; `side_tables.se_exceptions_rounded` where the source's SE exception table was rounded to `float16` before its plan was chosen (#355), which the rule's own measurement says, with the counts recorded as `se_exceptions_rounded` and `se_exceptions` (a source whose table is not rounded records neither); and `variant_table.lifted_contig` for `--lifted` where rows on an alt, random or unplaced contig have no `source_alid`, which that rule then cannot judge, with their count recorded as `lifted_contig_unjudged` (#504). Its proof asks the source through its 0.2 reader with exactly those changes applied (each masked cell missing and out of the tiers, the counts, each row's expected `source_alid`), so every change is compared, not skipped. A rebuild writes no `converted_from`. The rewrite is otherwise the proof that each format step changes no answer; its range PheWAS spans at most 10,000 variants and 2,500,000 cells, variants by Analyses (`RANGE_ROWS_ASKED`, `RANGE_CELLS_ASKED`), which every fixture release's whole range is within (ADR 0105 §3); where that narrows it, the log names the narrowed range and `format_rewrite.range_question_narrowed` records it (chromosome, start, end, the unbounded end, and the variants asked of how many), None otherwise. `scripts/convert_store_to_0_2_0.py` (`opengwasdb.store.convert`, issues #245 and #248) derives a new `0.2.0` release from a `0.1.0` one at an explicit `--into` path: every array is re-written as Zarr v3 with the sharding codec holding the same stored codes, so no value is re-encoded. It accepts every layout whose arrays the role table names — Dense Observed-Only and Reference-Completed, Ragged Observed-Only and Reference-Completed, and Hybrid — and refuses an array or group it cannot name a role for, a source that is already `0.2.0` (including a Hybrid with one component already converted), a Hybrid without its nested Dense Component, and -- before anything is written -- a source holding an SE above 65,504, naming each Analysis and array that holds one (issue #338): it copies stored codes, and leaving such an association out would mean rewriting z, the exception tables, the Top-Hit Index and a Ragged release's offsets, so the release is rebuilt instead. A Hybrid release is two Store Releases, so both of its manifests and both of its `data.zarr` trees are converted; a half-converted Hybrid is invalid under §20. Like every derived release it never writes its source, mints a fresh `release_id` and `created_at`, records the source `release_id` and the new layout in a `zarr_v3_conversion` provenance block per component, regenerates `overview.html` where the layout carries one, and publishes by rename only after the staged copy is verified **bit-identical** to its source and validates with no errors. It reads no source VCF, so conversion rather than a rebuild is the migration route for a store whose values are right and whose layout is old (ADR 0057). `scripts/restamp_store_to_0_1_0.py` (issue #143) derives a new `0.1.0` release from a `3.0` one at an explicit `--into` path. It reads no array: the reset renumbered the format and deleted the pre-release decoders, and did not change the bytes a build writes, so a `3.0` release already holds what `0.1.0` describes. It exists for `ukb-b`, where a rebuild is 13h30m (issue #148); the pilots are rebuilt. It refuses `0.1`, `1.0` and `2.0`, whose planes are genuinely different encodings. Like every derived release it mints a fresh `release_id` and `created_at` rather than inheriting the source's, regenerates `overview.html` — which embeds `release_id` in its header (ADR 0032) — so the release's own page agrees with its new identity (issue #164), and builds the destination in a staging directory, publishing it by rename only when the staged copy validates with **no** errors — an error string identical to one the source already carried is never subtracted (issue #164). Its source release is never written. `scripts/migrate_store_to_analyses_tsv.py` predates this policy: it rewrites `analyses.tsv` in place, which is outside the Provenance Amendment exception. Its targets are stores that should be rebuilt instead (ADR 0038 §5).
   **Per-variant N, `opengwasdb repair-sample-sizes STORE MANIFEST --byte-genome G --dbsnp D`** (*introduced in 0.4.0*, #588, ADR 0118) derives, from a 0.4.0 release built without per-variant N, the release the N-aware builder writes (§8, ADR 0117), and swaps it in at the same path. It takes the build's own manifest, Byte Genome, dbSNP table and Variant Reference (`--variant-reference`), and refuses each whose digest differs from the release's record (`provenance.reference_sequence`, `provenance.dbsnp`, `provenance.build_inputs`), and a manifest that does not name exactly the release's Analyses. Before anything is written it refuses a Reference-Completed release (repair its Observed-Only release, then complete that again), a release already carrying N, one before 0.4.0, a sibling named for the release (`.{name}.*`) it does not own, and a release lock under a parent's `.release-locks/` whose pid is alive (a dead pid's lock is logged and ignored). It reads each source at most once, its batches spilled beside the release as read: not at all where the manifest opts its N column out or its reader reads none, and no further where its N is the same on every row it yields, once that N is judged by §8's rules as a build judges the N its cells store: below 1, or under 1% of the Analysis's `sample_size`, it refuses the run, naming the Analysis, with nothing swapped. Each remaining source's rows are keyed as a build keys them (`variants.cpra.settle_sites` against the release's Byte Genome, a GRCh38 source only) and looked up among the release's CPRAs. A row its Analysis's Admission keeps (judged per batch as Pass 2 judges it) that meets a stored cell is its row only where its z, signed for the CPRA's ALT, and its SE, over the phenotype SD, agree with the cell (`validation.fidelity`); of those that agree, the first in source order is the cell's (ADR 0072). A row that meets a cell and disagrees is counted, not refused. A stored cell no row agrees with stops the run with nothing swapped, naming the Analysis, the cell's CPRA and its stored z and SE: no N is guessed. The rows are judged by §8's rules. Each flagged Analysis's codes are spilled to disk as one `uint32` column, and the grid is written from them, memory-mapped, by `write_dense_grid` a shard's rows at a time. The copy is staged beside the release (a reflink where the filesystem can) as `.{name}.repair-sample-sizes.staged`. It is written, given a fresh `release_id` and `created_at` on every manifest, `provenance.sample_size`, `provenance.sample_size_repair` (`command`, `opengwasdb_version`, `inputs`, `flagged`, and per Analysis examined `outcome`, `rows_read`, `rows_routed` (rows whose key met a stored cell), `rows_matched`, `rows_unmatched` (of those, rows that disagreed with it; `rows_matched` + `rows_unmatched` never exceeds `rows_routed`), `cells_unreached` (0)), and a `provenance.lineage` entry adding and dropping nothing (§2b). It is held to what the repair writes: a file added, changed or removed (by path, size and modification time) other than the manifests, `analyses.tsv`, `overview.html` and the `n` arrays (and a Hybrid's by-variant copy) refuses the run, naming each, with nothing swapped. It is not validated whole (owner, 12 Dec 2026). It is then swapped in by two renames through `.{name}.repair-sample-sizes.old`. Every run first settles what a dead run left: an unswapped copy is removed, a landed swap's backup is removed, and an original left as the backup is restored. Any other state is refused untouched. `--into PATH` publishes the copy at a new path and swaps nothing; only it accepts `--analyses` (a subset). It prints one JSON object: `store`, `destination`, `release_id`, `seconds`, `recovered`, `flagged`, `copy` (`seconds`, `bytes_consumed`), `peak_rss_bytes`, and `analyses`. `--prove-only` reads, matches, proves and judges every Analysis and stages, writes and swaps nothing; its spill still lies beside the release. A Hybrid release's cells are read from its Dense Component, through `dense_to_shared.npy`, and its Overflow. Its N is judged across both (`model.sample_size.judge_sample_sizes`) and written as `build-hybrid` writes it (#586): the Dense Component's grid (`write_dense_grid`), the Overflow's `n` plane (`write_sample_size_plane`), the Overflow's by-variant copy rebuilt from it (`build_variant_index`), and each component's half of the plan (`component_encodings`: `n_grid` on the Dense Component, `n` on the root).
3. **Rejected** — a store whose series this build does not implement cannot be read, and no amount of validation makes it readable. Every pre-reset release is in this category, and says so by name.

   **A wrong effect scale, `opengwasdb rescale-effects STORE TABLE`** (ADR 0122, opengwasdb-stores#643) derives, from a release that holds an Analysis on the wrong Stored Effect Scale, the release that holds it on the right one, and swaps it in at the same path. TABLE is a reviewed TSV of `analysis_id`, `basis`, `stored_effect_scale`, `n_cases`, `n_controls`, `source` and `reason`, and any of the optional columns `source_unit`, `stored_n_evidence`, `n`, `sd_to_undo`, `numeric_argument`, `beyond_tolerance`, `sample_size`, `sample_size_evidence`, `sample_size_kind`, `follows`, `trait_sd`, `trait_sd_evidence` and the five effect labels (§7b), in any order, each once: a table that lacks a required column, names one not listed, or names one twice is refused, naming the columns, and an optional column is refused on a row whose basis does not read it. A count the release holds is left blank or given equal: a table that restates one otherwise is refused, naming the Analysis. The basis gives the factor: `undo_sd`, the Analysis's own `original_sd`; `linear_0_1`, `original_sd / (k (1 - k))` with `k` the proportion of cases and an `original_sd` of 1 where the build divided by none; `label_only`, 1; `divide_sd`, `1 / s`, for an Analysis labelled `sd` with `original_sd_method = declared_standardised` whose SE is on the trait's own scale, in the unit its `source_unit` states (`ordered category code`, `count of days per week`): a `divide_sd` row without one, or whose unit says SD, standardised, z-score, rank or normalised, is refused, and so is a `source_unit` on any other basis, because the numbers cannot tell a trait in raw units from one rank-normalised before its model. The result of `divide_sd` is per SD as estimated from the study's own SEs, of a trait measured in that unit. `s` is never in the table: it is the SD the release's own observed cells imply, by the estimator a build uses (ADR 0029, the source-MAF tier: the median of `se * sqrt(2 f (1 - f) N)` with N the Analysis's `sample_size`, its dispersion their MAD), over at most 20,000 observed cells an Analysis read once from windows of the Dense grid (a Hybrid's Dense Component) spread along it; imputed cells are not evidence, a row whose `eaf_source` is `reference_panel` is refused (a build would estimate its SD by `estimated_from_reference_maf`), and so is one with no usable `sample_size`, each beside every other fault; a Ragged release has no grid, so each such row of one is refused by Analysis, beside every other fault. The same measure guards a `linear_0_1` row labelled `sd` and `declared_standardised`: it is refused unless its implied SD is within 15% of `sqrt(k (1 - k))`. A `divide_sd` row is refused where a build divided its SE already, where `s` is within 5% of 1, where the dispersion exceeds 0.5 (a build's `unstable_implied_sd`), or where fewer than 100 observed cells give it. `correct_sd`, `original_sd / (original_sd s)`, corrects an Analysis labelled `sd` whose `original_sd` a build estimated from its source's frequencies (`estimated_from_source_maf`) at a `sample_size` its per-variant N contradict: `s` is the SD its observed cells imply by the same estimator with each cell's own stored N (`encoding.n_grid`, ADR 0117, read in the same windows) in place of `sample_size`, over the cells that hold one and whose minor allele frequency is at least 10% (a departure from the build's estimator, which takes every frequency: rarer variants' SEs can be far larger than their N explain, ADR 0122 decision 27; an Analysis with fewer than 100 such cells is refused), and `original_sd s` is written to six significant figures. The same cells are measured at `sample_size` too, and every usable cell read up to the last that counted at its own N whatever its frequency, and all three are reported. A `correct_sd` row must state, in `stored_n_evidence`, why the stored N, not the recorded total, is the study's (a BOLT-LMM file's `n` can be the effective N, and then the stored N is the wrong one): a row without it, or whose evidence says effective, Neff or BOLT, is refused, and so is the column on any other basis. Where the release keeps no per-variant N for the Analysis (one N on every row of its file, or its N column opted out), a `correct_sd` row may type that N in `n`, a whole number of people: the Analysis's observed cells are measured as if each stored it, by the same estimator and limits; `n` is refused where the release keeps per-variant N for the Analysis, where it is no whole number, where its row's `stored_n_evidence` does not state it as a number (with or without thousands separators), where it is more than the release's `sample_size` or, where the release holds both, its `n_cases` and `n_controls` together, where it equals `sample_size` and the evidence does not name the frequencies the SD was estimated over as the fault (frequency, rare, MAF), and on any other basis. A `correct_sd` row is refused, beside every other fault, where the release keeps no per-variant N for the Analysis (`sample_size_scope` `analysis_level`) and it types no `n`, its N column was opted out (`provenance.sample_size.excluded`) and it types no `n`, its `original_sd_method` is any other, its `eaf_source` is `reference_panel` (unless the following holds), its `original_sd_method` is `estimated_from_reference_maf` and either its `eaf_source` is not `reference_panel`, the root manifest records no `provenance.completion` `ld_panel_id` and `ancestry`, that ancestry is not its `assigned_ancestry`, or its `stored_n_evidence` does not name that panel and ancestry (an Analysis that meets all of these is measured from the panel's frequencies its cells hold, and is refused unless its SD in each minor allele frequency band 10–20%, 20–30%, 30–40% and 40–50% is within 2% of the SD over them all, from at least 100 cells each; ADR 0122 decision 28), its `analysis_label` names an interaction or joint test (`interaction`, `2df`, `joint test`: such an SE depends on how common the exposure is as well), `s` is within 5% of 1, the dispersion in the trait's units (`original_sd` times the measured MAD) exceeds 0.5, or fewer than 100 cells give it. `undo_estimate`, the Analysis's own `original_sd`, undoes an SD a build estimated and divided by (`original_sd_method` `estimated_from_source_maf`, `estimated_from_reference_maf` or `estimated_from_beta_distribution`) for an Analysis labelled `sd` whose effects were per SD at their source, and gives `sd` only: an SD the source gave (`source_provided`) is the study's own, and is refused. Its row states the SD it undoes in `sd_to_undo`, refused unless it equals the release's `original_sd` (a list kept from before a correction is refused rather than applied), and exactly one of `source_unit`, the source's wording, which must say SD, standardised, z-score, rank or normalised (not negated: unstandardised, non-standardised, not normalised), and `numeric_argument`, an argument from the source's numbers that its effects were per SD, which must state a number; the line records which. Its observed cells are measured by the same estimator over cells of a minor allele frequency of at least 10%, at each cell's own stored N where the release keeps one, else at the one N the row ends with (refused where that N is no whole number of people), and the undone SD (that measure times the factor) must be within 15% of 1, or the row must say why not in `beyond_tolerance` (conditioning, as in a trio model, raises an SE without the effect being on another scale); a `beyond_tolerance` on a row within 15% is refused. A row whose `analysis_label` names an interaction or joint test is refused. `sample_size_only`, 1, records a sample size and nothing else: its `stored_effect_scale`, `n_cases` and `n_controls` must be the release's. Any row of an Analysis whose `sample_size_scope` is not `variant_level` may record its `sample_size`, a whole number of people that its `sample_size_evidence` states as a number (with or without thousands separators), and with it, optionally, its `sample_size_kind`, one of the vocabulary's; `sample_size_evidence` and `sample_size_kind` are refused without a `sample_size`, and a `variant_level` Analysis's N is its cells'. The N a row records is applied before its factor is judged: a `divide_sd`, `linear_0_1` or `undo_estimate` row is measured at it, and a `correct_sd` row's typed `n` must equal it. An `analysis_level` Analysis's imputed cells do not depend on its N, which cancels from their beta and SE, so no cell moves for it. Every stored SE of the Analysis, observed and imputed, is multiplied by the factor and rounded once to the plane's type: the Dense plane, the Overflow in both orders, every Top-Hit tier and every Indexed Variant Subset. An `int8_residual` plane's codes are not changed: the Analysis's intercept in each `se_coefficients` moves by `log(factor)` (refused where `float32` cannot carry it within 5e-7) and each of its exact exceptions is multiplied, so every cell decodes times the factor. `z`, `eaf`, `n`, `r2_pred`, the Top-Hit membership, Clumps and Rho are unchanged, and beta follows (§6). `stored_effect_scale`, `original_effect_scale`, `original_sd`, `original_sd_method`, `original_sd_dispersion`, `sample_size_kind`, `n_cases` and `n_controls` become what a build on that scale writes; after `divide_sd`, `original_sd` is `s` to six significant figures (the factor is `1 / s` as written), `original_sd_method` is `estimated_from_source_maf`, `original_sd_dispersion` the measured dispersion, and `original_effect_scale` the stated `source_unit`; after `correct_sd`, `original_sd` is `original_sd s` and `original_sd_dispersion` the measured dispersion in the trait's units, and `original_sd_method`, `original_effect_scale` and `sample_size` stand; after `undo_estimate`, they are what a build of a source per SD writes: `original_sd` and `original_sd_dispersion` blank, `original_sd_method` `declared_standardised` and `original_effect_scale` `sd`; after `sample_size_only` the scale columns stand. A row that records a `sample_size` writes it, its `sample_size_kind` where it gives one, and, in a release that holds `completion_reference_n`, the same N there, as a build spells it, so that an imputed row's `effective_n` is stated from it. Before anything is written it refuses an Analysis the release does not hold, or records as already rescaled (a line whose factor is not 1) unless its row names in `follows` the `at` of its last line; a row with `follows` for an Analysis no line rescaled, or naming another `at`, is refused, as is a row of an Analysis whose release row is not what its lines wrote (each column as the last line that wrote it left it); a row of a basis that moves no cell (`label_only`, `sample_size_only`, `labels_only`) is never a second rescale, needs no `follows` and is refused one; a basis its metadata contradicts, a log scale without both counts (unless its row says they are unknown, below), an SE stored other than as a floating-point value or an `int8_residual` plane, a stale Indexed Variant Subset, and the siblings and locks `repair-sample-sizes` refuses. A rescaled SE that is not finite, is above 65,504 (§15; a `float32` exception or tier would hold it), is 0, or leaves the type's normal range refuses the run with nothing swapped, naming each Analysis. An `int8_residual` plane's predicted cells are not decoded to see: for each Analysis whose factor exceeds 1, the largest SE its model can decode, from its coefficients, a predicted code of at most 127 and the most extreme frequency a cell of the plane can decode (a `float32` plane's own values; within the EAF codes' range of a variant's `eaf_baseline`, rounded to `float32` as a reader rounds a cell, an end that rounds to 0 or 1 taken as the nearest `float32` inside; a variant's `eaf_reference`; or an `eaf_exception_value`), times the factor, must not exceed 65,504, or the plan refuses it with every other fault: an upper bound, which may refuse an Analysis no cell of which would cross, and pools the frequencies of every Analysis of the plane. An array of frequencies of a kind it does not know makes the bound infinite. Each array is reduced once to its extrema, in whole inner chunks across the run's workers. The release gets a fresh `release_id`, a `provenance.lineage` entry (§2b) and, on the root manifest, `provenance.effect_rescale`: the `command`, and per Analysis its `basis`, `factor`, scale columns `from` and `to`, `source`, `reason`, engine version and time, and, where its basis read its cells, `implied_sd`: the `sd`, `dispersion` and number of `cells` measured; a `divide_sd` line also carries its `source_unit`; a `correct_sd` line's `implied_sd` also carries `n`, the least, median and most stored N it used, and `maf_min`, the frequency floor (`0.1`), and the line carries `implied_sd_at_sample_size` (`sd`, `dispersion`, `cells`: the same cells at the recorded `sample_size`), `implied_sd_all_frequencies` (`sd`, `dispersion`, `cells`, `n`: every usable cell of the same windows at its own N, at least as many cells) and its `stored_n_evidence`, and, where it typed one, `n` as typed, a string, to which its `implied_sd`'s `n` is held (that N least, median and most); a `correct_sd` line of an Analysis measured from a panel's frequencies adds `frequency_panel` (`ld_panel_id`, `ancestry`) and `implied_sd_by_frequency` (`bands`, each band's `maf_min`, `maf_max`, `sd`, `dispersion`, `cells` and `n`, together exactly `implied_sd`'s cells, and `within`, the limit each band's SD is held to, `0.02`). An `undo_estimate` line carries `implied_sd` with `n` and `maf_min`, and exactly one of `source_unit` and `numeric_argument`, and `beyond_tolerance` where its row gave one; its factor is its `from`'s `original_sd`, and its `to` the scale columns above. A line whose row recorded a sample size carries `sample_size_evidence`, and its `from` and `to` hold `sample_size` and, in a completed release, `completion_reference_n` beside the scale columns, the same keys on both. An Analysis may have more than one line, in the order written: each later line's `from` is the line before it's `to` on the keys both hold, and a line of a basis that moves cells (any but `label_only`, `sample_size_only` and `labels_only`), after a line of the Analysis whose factor was not 1, carries `follows`, the `at` of the line before it; no other line carries it. A reader accepts those shapes and no other, and the command holds the record it would write to them before it writes any cell. Each Indexed Variant Subset is restamped with the new release. No other file changes, and the run refuses if one does. `--into PATH` writes the copy to a new path and swaps nothing. A run holds its destination for its whole run, from settling what a run before it left to publishing, by an exclusive `flock` on `.<name>.rescale-effects.lock` beside it; a second run to the same destination is refused at once, naming the first. That file records a stage before one is made, and outlives a run that dies with one: a staged copy or backup is removed only where it proves a run of this command made it, and anything else at those paths is refused, untouched, as is a source at the stage, backup or lock path. `--plan` prints each factor and implied SD (for `correct_sd`, at each cell's own N and at `sample_size`) and writes nothing.

   **An SD that is known, not measured, by the same command** (ADR 0122, amendment of 30 December 2026). An interaction's SE depends on how common its exposure is, so the SD its cells imply is not its trait's. `known_sd`, to `sd` only, reads no cell. Its row states `trait_sd`, the trait's SD as a plain positive decimal without trailing zeros, and `trait_sd_evidence`, which must state that number; `1` says the study standardised the trait before its model, and its evidence says how. Both columns are refused on any other basis. The factor is the release's `original_sd`, or 1 where it holds none, over `trait_sd`. After it, a `trait_sd` of `1` leaves what a build of a source per SD writes (`original_sd` and `original_sd_dispersion` blank, `original_sd_method` `declared_standardised`, `original_effect_scale` `sd`); any other leaves `original_sd` the `trait_sd`, `original_sd_method` `source_provided` and `original_sd_dispersion` blank, and `original_effect_scale` stands. An SD given by another study of the trait is written as `source_provided` too, being provided and not estimated from the release: the line's evidence says whose it is. It refuses an Analysis not on `sd`, and one whose `original_sd_method` is `source_provided` already. Its line carries `trait_sd` and `trait_sd_evidence`, to which its factor and its `to` are held, and no `implied_sd`.

   **Effect labels and source units, by the same command** (ADR 0128). A row of any basis but `sample_size_only` may state any of the five effect labels (§7b): a label it states is set, and a blank keeps the release's. `labels_only`, 1, sets labels and no scale column, and refuses a row that states none; its `stored_effect_scale`, `n_cases` and `n_controls` must be the release's, or the counts blank. `undo_sd` and `label_only` may give `source_units`, with the `effect_unit` the row states: `original_sd_method` becomes `unavailable`, `original_effect_scale` the unit, and `original_sd` and `original_sd_dispersion` blank. `label_only` to `source_units` is refused where a build divided the SE, whose numbers are then per SD. No basis takes an Analysis out of `source_units`. An `undo_sd` or `label_only` row to a log scale may say its case counts are not known, `unknown` in both `n_cases` and `n_controls`: both are then blank and `sample_size_kind` stands, which must be stated and not `case_control` (§7). `unknown` in one count, or on any other basis or target, is refused, and so is a blank the release does not fill. An Analysis whose `effect_type` is an interaction's is refused by `correct_sd` and `undo_estimate`, as one whose `analysis_label` names an interaction is. A row that leaves labels which contradict each other or the scale is refused before anything is written. Where a row states a label, its line's `from` and `to` hold all five beside the scale columns; no other line holds one, and a line into `source_units` always does. The five columns are added to a release that lacks them, blank for every Analysis no row labels.

There is no support window for older remainders: a known series reads every remainder within it.

**A 0.3 or older release reaches 0.4.0 only by option 1, a rebuild** (§21.3, ADR 0108
§8). Epic #367's rebuild of the 0.3.0 Stores runs at 0.4.0.

**Reference Completion preserves its source's `format_version`**, because it writes into the source's arrays and therefore its encoding. A build that can read a source but cannot write that format MUST refuse to complete it, rather than stamp a version onto arrays it did not encode that way. Which sources that leaves depends on the package's series:

- **A 0.3 package**: a completed release is its source's format but for the count of associations left out for an SE above 65,504, which every completion records and which moved a `0.2.2` source's completion to `0.2.3`, and for the ALID sidecar, which every completion writes for its axis since #467, so a `0.2.2`, `0.2.3` or `0.3.0` source completes to `0.3.0` (§21.3). A 0.3.1 Hybrid's completion carries the collision record and retains the root's stamp. Since #381 it refuses a `0.1.0` or a `0.2.0` source, converted or built: both sort an indel's alleles (§4), so it is rebuilt and the rebuilt release completed; the message says so.
- **A 0.4 package** (*introduced in 0.4.0*, ADR 0108 §8): a `0.4.0` source completes to `0.4.0`, and every older source is refused, by its `format_version`, naming it and saying to rebuild it at 0.4.0: completing one would place REF:ALT panel variants, signed for ALT, beside the source's A1-signed ones. Its Byte Genome refusals are §2's, and what it fills is §13's.

### 21.5 Migrating to 0.4.0: the rename

*Introduced in 0.4.0* (issue #517; owner, 28 Nov 2026). The key is called **CPRA**, not
ALID: ALID named the alphabetical scheme 0.4.0 replaces. Every name of the 0.4.0 format
that said ALID says CPRA, and the Variant Table's allele columns say what they hold. The
allele columns change meaning as well as name (§5): 0.3's `effect_allele`, the first
column, was the allele every statistic is signed for; 0.4.0's first is `ref`, which no
statistic is signed for, and the signed allele is the second, `alt`. **Code ported by
renaming `effect_allele` to `ref` signs for the wrong allele**: port it to `alt`. A
0.4 reader reads each 0.3 name in a 0.3 release and each 0.4.0 name in a 0.4.0 release,
by the release's `format_version`, never by which files are present (ADR 0105 §5); a
0.4.0 release carrying a 0.3 name fails its closed envelope (§1). No CLI option or
command is renamed.

| 0.3 name | 0.4.0 name | where |
|---|---|---|
| ALID, `chr:pos:A1:A2` | CPRA, `chrom:pos:REF:ALT` | the key (§4.0) |
| `alid` | `cpra` | Variant Table column; resolved rows and `variants_table()` rows (§19) |
| `effect_allele` | `ref` | Variant Table column, the first allele; resolved and table rows. **Meaning changes**: `effect_allele` was the signed allele, and `ref` is not; the signed allele is now `alt` |
| `other_allele` | `alt` | Variant Table column, the second allele; resolved and table rows. **Meaning changes**: `other_allele` was not the signed allele, and `alt` is the effect allele of every statistic |
| `source_alid` | `source_cpra` | Variant Table column; resolved and table rows (§4.0 redefines its value) |
| `variant_alid_utf8.npy` | `variant_cpra_utf8.npy` | the CPRA sidecar (§4.0) |
| `variant_alid_offsets.npy` | `variant_cpra_offsets.npy` | the CPRA sidecar |
| `variant_alid_keys.npy` | `variant_cpra_keys.npy` | the CPRA sidecar |
| `variant_alid_order.npy` | `variant_cpra_order.npy` | the CPRA sidecar |
| `variant_source_alid_state.npy` | `variant_source_cpra_state.npy` | the `source_cpra` sidecar |
| `variant_source_alid_utf8.npy` | `variant_source_cpra_utf8.npy` | the `source_cpra` sidecar |
| `variant_source_alid_offsets.npy` | `variant_source_cpra_offsets.npy` | the `source_cpra` sidecar |
| `variant_rsid_bytes.npy`, `variant_rsid_rows.npy`; Validation Rules `variant_table.rsid_index`, `variant_table.rsid_rows` | `variant_rsid_index.npy`, `variant_rsid_index_rows.npy` (dbSNP's integer rsid index) and `variant_rsid_alias_merged.npy`, `variant_rsid_alias_current.npy` (the alias index); the manifest's `provenance.dbsnp`; Validation Rules `variant_table.rsid_integer_index`, and the new `variant_table.rsid_alias_index`, `variant_table.rsid_dbsnp` and `manifest.dbsnp` | rsid lookup (§4.0, ADR 0110). **Meaning changes**: a row's rsid is dbSNP's for its CPRA, not its sources', and a merged rsid finds its variant through the alias index, which the answer reports |
| `variant_table.alid_sidecar` | `variant_table.cpra_sidecar` | Validation Rule (§20.0a) |
| `variant_table.source_alid_sidecar` | `variant_table.source_cpra_sidecar` | Validation Rule |
| `variant_table.source_alid` | `variant_table.source_cpra` | Validation Rule |
| `variant_table.indel_order` | `variant_table.cpra_shape` | Validation Rule |
| — | `manifest.cpra_normal_form`, `manifest.reference_sequence`, `manifest.cpra_admission`, `manifest.lift_reference_changed`, `variant_table.cpra_unique`, `variant_table.ref_alt`, `variant_table.indel_left_aligned` | new Validation Rules |
| — | `cpra_normal_form`, `provenance.reference_sequence`, `provenance.admission` | new manifest entries (§2) |
| `#opengwasdb-variant-reference<TAB>1`; columns `alid`, `a1`, `a2` | `#opengwasdb-variant-reference<TAB>2`; columns `cpra`, `ref`, `alt` | Variant Reference input (§4.0) |
| `target_alid` | `target_cpra` | `lift_collisions.tsv` beside the Admission Record (§4.1) |
| `dropped_alids` | `dropped_cpras` | `check-observed-view` JSON, a Hybrid's `components.overflow.axis` (§20.4) |
| `admission/16` | `admission/17`, adding `ref_mismatch`, `allele_not_reference`, `indel_reference_mismatch`, `lift_reference_mismatch`, `contig_not_primary`; then `admission/18` (#540, #542, #543), keeping a lifted SNV whose GRCh38 REF is the source's other allele and a GWAS-SSF `hm_code` 14–16 row whose raw position checks out against dbSNP, and adding `lift_rsid_disagrees` | Admission rule set (§4.0) |
| `imputed` (a Reference-Completed component's mask) | `r2_pred` | `data.zarr` array, wherever `imputed` was (§15.1; epic #556). **Meaning changes**: a `uint8` score code, 1 to 254 on an imputed cell and 255 on every other, where `imputed` was 0 or 1. A 0.4.0 Reference-Completed component carrying `imputed` is refused; none was published. The `imputed` Association Status, `n_imputed` and the provenance names keep their names |

**Column order changes too.** A 0.3 `variants_table()` or resolved row gives `alid`,
`chromosome`, `position`, `effect_allele`, `other_allele`, `rsid` (and `source_alid`); a
0.4.0 one gives `chromosome`, `position`, `ref`, `alt`, `cpra`, `rsid`, `source_cpra`,
the Variant Table's order without `variant_index` (§4.0, §19). The Variant Table keeps its
column positions: `ref`, `alt`, `cpra` and `source_cpra` stand where `effect_allele`,
`other_allele`, `alid` and `source_alid` stood.

**`variants.tsv.gz` and its `.tbi` keep their file names, and the table's columns are
renamed** as the table above says; its row order is §4.0's. Unchanged in name: the
position sidecar (`variant_position*.npy`), `variant_index`, and every name outside the
variant axis. Outside this
specification, an LD Store's `alid`, `a1`, `a2`, `a1_frequency`, `alid_index`,
`alids_left_out` and `alid_mmap` are `cpra`, `ref`, `alt`, `alt_frequency`, `cpra_index`,
`cpras_left_out` and `cpra_mmap` from LD Store format 0.3.0 (#462, ADR 0111), and code
identifiers move with #517's slices as each is touched (ADR 0108).
