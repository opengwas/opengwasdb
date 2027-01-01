# A build may name a BESD file set's indel references

## Status

**Proposed**, for the owner's decision. It would amend ADR 0079 §2 and ADR 0108 §5 (ruling 3,
"an undeclared indel is dropped") for BESD builds that name a table. Nothing changes for a build
that names none, or for any other source format.

## Context

A BESD file set's `.esi` gives each variant an effect allele and another, and says of neither that
it is the reference. So `build-ragged-besd` drops every indel. On BrainMeta's cis-eQTLs that is 9%
of the associations, and most public QTL sets are distributed this way.

ADR 0108 §5 declined to orient such indels from the genome: it settles 6–14% of them, nearly all
insertions, and a both-fit indel cannot be settled by its flanks. Other evidence does settle them.
Of the two variants an indel's alleles could spell, usually only one is known in the population the
source studied, and its frequency there is the source's. On BrainMeta's 1,082,106 indels,
gnomAD's common European variants and the EUR LD panel's frequencies settle 86%. On chromosome
10, where both could decide, they agreed on 28,295 of 28,301.

How good such evidence is depends on the source: its ancestry, whether it reports frequencies, what
panel it was imputed to. That is a judgement about one source collection, not a rule of the engine.

## Decision

1. **`build-ragged-besd --indel-references <table>`** names the reference of a file set's indels: a
   TSV of `chromosome`, `position`, `ref` and `alt`, in `--source-build`'s coordinates. It is a build
   input with a recorded lineage, as the sample-size table is (ADR 0067). How it was derived is the
   Source Collection's to document.
2. **The table is taken as the source's declaration, and is checked as one.** The named reference
   must be what GRCh38 carries, after the lift where there is one. A row where it is not is dropped
   as `indel_reference_mismatch`, or `lift_reference_mismatch` when lifted. The indel is then
   normalised, and its statistics signed for ALT, by the path every declared indel takes (ADR 0108).
3. **An indel the table omits stays dropped**, as `indel_reference_undeclared`. The engine never
   infers a reference: not from the genome, a frequency or an rsid.
4. **A table that cannot be trusted is refused**: one naming both alleles of an indel as its
   reference, holding a row that is no indel, or naming none of the file set's.
5. **It needs a Byte Genome**, so it is for 0.4.0 builds only: a 0.3.0 build checks no reference.
6. **`provenance.indel_references`** records the table's path and sha256, how many indels it names,
   and how many `.esi` rows it declared and left undeclared. `format_version` does not move.

## Consequences

- The check cannot catch a wrong reading that also fits the genome, which at a repeat is most of
  them. Such an indel is stored as another variant, its sign reversed. The table must therefore
  leave out what its evidence does not settle, and an omission costs only that indel.
- Two rows that are one indel spelt at two places in a repeat claim one CPRA, and both are
  dropped (spec §4.1, a file set that lists one variant twice), counted as `off_axis`.
  BrainMeta chromosome 10 has none.
- `--variant-reference` checks a lifted indel as a pair of alleles, before left-alignment, as it does
  for `build-ragged-ssf`. Its counts for indels are therefore approximate; it cannot fail a build on one.
- An rsid is not such evidence. On BrainMeta chromosome 10, dbSNP settled 16% of indels by rsid,
  and about a quarter of those disagreed with the frequencies.
- A Store can now hold indels whose reference its source did not state. Its provenance says so.
