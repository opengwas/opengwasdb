# LD Stores and completion panels take the CPRA identity: LD Store format 0.3.0

> **Superseded in part, §6 (completion panels keyed on read), by
> [ADR 0114](0114-cpra-native-completion-panels.md)** for every panel generated from now on: a
> CPRA-native panel is keyed by CPRA and signed for ALT when it is generated, and a completion
> checks its genome digest once and reads its rows as written. §6 stays for the panels built
> before, until the 0.4.0 cutover (#526 stage 7).

**Status: Accepted (29 Nov 2026).** The owner ruled on
[#462](https://github.com/opengwas/opengwasdb/issues/462) (29 Nov 2026) that completion
panels and LD Stores are built once, at the CPRA identity. The orchestrator of epic #525
accepted this ADR's names and version in its round-2 ruling. It carries out
[ADR 0108](0108-indel-alids-are-normalised-against-the-release-assembly.md)'s Implementation
item 7 and §7 ("Panels and LD Stores are spelt once"). It supersedes the sorted spelling of
[ADR 0089](0089-variant-identity.md) for every LD Store and Genotype Store a build writes from
now on. Stores built before stay readable, and validate as their own version.

## Context

Every LD Store written so far keys a variant by its **sorted spelling**: both alleles sorted,
an indel's too. r is signed for A1, the allele sorted first
(`opengwasdb.variants.sorted_spelling`). The GWAS Stores moved to reference-first indels at
0.2.2 (ADR 0079), and move to the CPRA at 0.4.0 (ADR 0108). That leaves the LD Stores with
two silent defects:

- **A deletion is missing.** `TA>T` and `T>TA` at one position share the sorted spelling
  `T:TA`. A build kept one of them (`duplicate_reversed_indel`), and a lookup of the other
  found nothing, or found the wrong row.
- **Signs differ.** An SNV whose REF sorts after its ALT has r signed for its ALT in the LD
  Store, and statistics signed for its REF in a 0.4.0 Store. A join on the key string matches
  it and mis-signs it.

Measured on HGDP+1kGP EUR chr22 (below), the sorted build drops 1,081 variants this way, and
every one of them is a deletion. 60,343 of its 119,632 variants have their A1 as their REF.

## Decision

1. **LD Store format 0.3.0** (Genotype Store 0.2.0). A store keys its variants by CPRA, formed
   by ogquery's `to_cpra` (SNVs in bulk by `to_cpra_snvs`) against the GRCh38 Byte Genome,
   with the source's REF declared. r is signed for ALT, and so is every signed statistic.
   This is the first LD Store version to change the meaning of `variants/`, so it is a new
   version (ld-store §13).
2. **Names.** On 0.3.0:
   - `variants/alid`, `a1`, `a2` and `a1_frequency` become `cpra`, `ref`, `alt` and
     `alt_frequency`;
   - the key index `variants/alid_index/{alid,row}` becomes `variants/cpra_index/{cpra,row}`;
   - the count `counts.alids_left_out` becomes `counts.cpras_left_out`;
   - the ADR 0098 companion `variants/alid_mmap` and its root attribute `alid_mmap` become
     `variants/cpra_mmap` and `cpra_mmap`.

   The structures are unchanged. Older stores keep their names. The names come from the version,
   never from which directories exist:
   - a reader and validation take them from the recorded `format_version`
     (`ogquery.ld.format.identity.key_columns`, `layout.index_names`,
     `validation.recorded_index_names`);
   - a writer takes them from the table it writes;
   - they are passed down every companion read and write.

   So no column changes meaning under the same name, and a stray directory redirects nothing.
3. **`cpra_normal_form`** is required on 0.3.0 and forbidden before it. It is exactly a 0.4.0
   Store Release's entry (store-format §2), with the Byte Genome's sequence digest, so one
   comparison serves a release against a store. One parser reads it for both kinds
   (`ogquery.format.parse_cpra_normal_form`). Joining closed chromosomes
   (`StoreWriter.join`) requires every input's form to be the output's. A sorted store's form is derived from its
   version: `alleles: sorted`, `signed_for: a1`, `indels: as_spelt`, no sequence. That equals
   a 0.2.1-or-earlier release's form.
4. **The join guard** (ADR 0108 §9), `ogquery.ld.format.require_ld_joinable(release, store)`.
   A 0.4.0 release joins only a CPRA store on its own sequence. A 0.3 release joins only a
   sorted store, by translating its reference-first indels (ADR 0106 §6). Every other pair
   raises `CpraNormalFormMismatch`, naming both forms, with no override. Clumping calls it at
   `open_ld_stores` and again in `compute_clumps`, so validation's re-clump has it too.
   `LDStore.matrix`, `proxies` and `clump` run it first when given the `release`. Opening any
   LD Store or Genotype Store records its form (`format.record_opened`), a sorted one included,
   so a release opened beside a store of another form warns.
5. **Builds and the import.**
   - The LD build declares the pvar's REF. A record whose REF the genome does not carry is
     dropped as `ref_mismatch`, and one off the genome's A/C/G/T as `off_sequence`.
   - Two records forming one CPRA are refused, naming both. An insertion and a deletion are
     two CPRAs, so `duplicate_reversed_indel` retires on 0.3.0.
   - The Pan-UKB import lifts each row by its REF span (`span_lift`): an indel by
     `project_indel_span`, and an SNV or substitution by `span_in_one_block` then `to_cpra`.
     It reads the Byte Genome in place of its own FASTA scan. Its losses take the span
     lift's names (`lift_unmapped`, `lift_off_primary`, `lift_reference_mismatch`,
     `allele_not_reference`).
   - Pan-UKB's REF is declared, so its AF and r are for ALT as published, and nothing is
     negated.
   - A row any base of whose REF span several chains place is dropped as
     `liftover_ambiguous` (ADR 0101). The highest-scoring chain does not settle it.
   - An import opens and verifies the Byte Genome once, and lifts every chromosome through that
     one mapping.
   - `--byte-genome` is required on `ld build` and `ld import`, and `--fasta` is gone.
6. **Completion panels** keep their files. The panel loader **can** key each panel row by
   `to_cpra` against the Byte Genome (`ld_panel.load_block(genome=…)`). The declared reference
   is the block's `REF` column or the indel-reference table. A row whose `EA` is its CPRA's REF
   is flipped: its eigenvector row is negated and its EAF complemented. An SNV whose alleles
   miss the genome's base is unplaced (`allele_not_reference`). A declared reference that is
   neither allele is unplaced too (`reference_not_an_allele`), never read as no declaration.
   Without a genome, a 0.3 source's completion keys rows by ALID, as before.

   *Note (29 Nov 2026, #517's completion slice):* `complete-dense --byte-genome PATH` now wires
   it. Completion verifies the genome before touching the checkpoint and requires the
   source's `cpra_normal_form` digest (spec §2). The planner atomically saves one snapshot
   per CPRA-keyed block with the keys, ALT orientation and frequencies, and placement counts.
   Workers reopen their snapshots by path, and the reference EAF writer reads the keys
   and ALT frequencies block by block. The planner owns the indel-reference handle used
   for both placement and provenance. It complements EA frequencies from their decimal
   spelling before rounding to binary floats. Repeated ALT frequencies agree if they
   round to the same float32. A CPRA with conflicting frequencies carries no reference EAF.
   Resume verifies the genome, source identity and panel digest before reusing snapshots
   or fills. Dense also checks the file identity of the panel inputs throughout a run
   (spec §12.1). A change, including a retargeted ancestry or chromosome link, bars reuse
   of that checkpoint even after the original panel returns. An interrupted panel digest
   can be recorded while the checkpoint is empty of prepared blocks and completed fills.
   `complete-hybrid` uses the same verified genome for Dense Component completion and
   rebuilds the shared Variant Axis and Overflow mapping by CPRA. The shared manifest records
   the Dense Component's panel placement counts.

   *Note (30 Nov 2026, #517 and #524):* Ragged completion uses the same prepared blocks
   and tests retained-region membership on canonical CPRA coordinates. Its resume verifies
   the source, Byte Genome, LD panel and derived dbSNP table before reusing any block results.
   The Ragged Observed-View Check verifies the recorded genome and panel, then uses the same
   retained-region geometry.

   **Method ruling (owner, 30 Nov 2026, epic #525).** Format 0.4.0 retains the existing
   imputation method. The cubic rescaler's even terms can shift z after ALT orientation.
   OGS-00003 imputed the same 2,916,759 cells across both formats. Among 100 sampled cells
   aligned to ALT, the largest absolute z shift was 0.058 and one z near zero crossed zero.

   **This refines ADR 0108 §7's "spelt once, at panel build"** (orchestrator's ruling, round 1).
   A panel row is now spelt **once per completion, by the one owner (`to_cpra` against the
   release's Byte Genome), with the panel file unchanged**. The owner and the genome are the
   ones a build uses, so the panel's CPRA is the release's. The lookup runs once per panel site.
   - **Measured on HGDP+1kGP EUR chr22** (20 blocks, 184,594 rows; `scratchpad/real/panel_cost.py`):
     - load time per block: 111.3 ms by ALID, 128.6 ms by CPRA, so +17 ms per block, or 1.9 µs
       per row;
     - rows placed: the same 174,461 either way;
     - 87,183 rows flipped;
     - 73,580 rows keyed differently from their ALID;
     - unplaced: 0 SNVs off the genome, and the 10,133 indels the panel declares no reference
       for, as before.
   - **Consequence:** panel files do not depend on the spelling, so #526's panel regeneration
     need not wait for #462.
7. **`sorted_spelling`** stays only to read and validate 0.1.0 and 0.2.0 stores, and to
   translate a 0.3 release's lookups. No build path uses it.

## Measured (29 Nov 2026)

**HGDP+1kGP EUR chr22**, k = 10, × 511, both builds from the same pgen, keep and PC File
(`scratchpad/real/compare.py`):

| | base (0.2.0, sorted) | head (0.3.0, CPRA) |
|---|---|---|
| variants | 119,632 | 120,713 |
| dropped as `duplicate_reversed_indel` | 1,081 | — |
| `ref_mismatch`, `off_sequence` | — | 0, 0 |
| wall, peak RSS | 1:34, 2.9 GB | 1:40, 5.8 GB |

- Every old variant is in the new store. The 1,081 the new one adds are all deletions.
- 60,343 old A1s are the new REF.
- Frequencies agree after the complement, to 3.0×10⁻⁸ (float32).
- **1,000 random pairs within 3 Mb:** 484 equal, 516 negated exactly (code for code), and 0
  otherwise.

The Pan-UKB chrX import is in the #462 report.

## Consequences

- Every published LD Store and Genotype Store is a sorted store. A 0.4.0 Store Release
  cannot be clumped against one: the guard refuses. #526's builds (#428 R1, the X/Y/MT LD
  references, Pan-UKB chrX R3) write 0.3.0.
- A 0.3 Store cannot be clumped against a 0.3.0 LD Store. A 0.3 Store keeps its sorted stores
  until it is rebuilt at 0.4.0.
- A Genotype Store built for Y clumping is a CPRA store. The same pairing applies.
- `opengwasdb-stores`' catalogue, walkthrough and build generators name the LD columns, and
  so must move with this (CLAUDE.md, "Docs for this package live in a sibling repository").
- `validate` checks a CPRA store's keys for shape (normal by shape, A/C/G/T, REF ≠ ALT). It
  does not check REF against the Byte Genome. The build formed every key through `to_cpra`.
  A `validate --byte-genome` for LD Stores is left open.
