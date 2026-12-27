# A Store says whose allele frequencies an Analysis holds

## Status

Accepted, as the record of rulings the owner, Gibran Hemani (`explodecomputer`), has already
made: on 26 December 2026, that a study with no allele frequency of its own is given the LD
panel's, marked as the panel's (opengwasdb-stores#640); and opengwasdb-stores ADR 0046 §8,
accepted on 27 December 2026. Issue [#609](https://github.com/opengwas/opengwasdb/issues/609),
for [opengwasdb-stores#643](https://github.com/opengwas/opengwasdb-stores/issues/643).

The owner's are these, and no more: the panel's frequency stands in and is marked as the
panel's in the Store (point 1's marking, not its column or vocabulary); Assigned Ancestry is
the publication's, `source_trusted_no_af`, and no fit is made (point 4); such an Analysis is
admitted `unverified`, never `passed` (point 3's outcome); and checking its effect direction
against an independent study is the registry's (Consequences). Everything else here is
implementation: the column and its values, `format_version`, how the check, the audit, the
resolver, the Catalogue and the SD estimate leave the panel's frequencies out, validation,
the splice, BESD, and what a generator writes.

## Context

opengwasdb-stores#640 gives a study that reports no allele frequency the LD panel's, by
variant and allele, and marks each filled row as the panel's in the source file. 732
Analyses planned for OGS-00011 are filled this way. The engine read none of that marking,
so it took the panel's frequencies for the study's:

- **The EAF orientation check passed falsely.** Without a reference, each Analysis is
  correlated with the consensus of the others (ADR 0037 §6, spec §9.1). The panel's
  frequencies agree with any panel of their ancestry, and with each other, so the check
  says `passed` for a study whose effect direction nobody has checked. A test build of one
  study and three panel-filled copies of it records `passed` for all four.
- **The ancestry fit is circular.** A fit to the EUR panel's frequencies returns EUR.
- **The phenotype SD is mislabelled** `estimated_from_source_maf`.
- **A user cannot tell.** `eaf_scope = association` reads as the study's own.

## Decision

1. **One column, `eaf_source`**, per Analysis, in the build manifest, the resolve manifest
   and `analyses.tsv`: `study` or `reference_panel`. An absent column or a blank cell is
   `study`, in a manifest, a Store and an Increment being spliced. Any other value is
   refused, naming the Analysis. A builder copies it, a blank cell as `study`.
2. **The column is additive**, so `format_version` does not move. A manifest without it
   builds a Store without it, byte for byte as before, and a Store read and written back
   without it stays without it (`Analysis.eaf_source` is `None` there). Readers that do not
   know the column ignore it: ogquery 0.23.2 reads every column of `analyses.tsv` as text.
3. **The orientation check leaves a panel Analysis out**, under every baseline, a supplied
   reference included. It records `unverified`, with no `r` and an `n` of 0, and its
   provenance record carries `eaf_source: "reference_panel"` and a note saying why. It joins
   no consensus and does not count towards the three a consensus needs. Nobody failed to
   verify it, so it never makes a build need `allow_unverified`, and `validate` reports it
   under `eaf_orientation.panel_frequencies`, apart from `eaf_orientation.unverified`.
4. **No ancestry fit is made.** The resolver still reads the source as far as it would have,
   so its cost is unchanged, but fits nothing; `assign-ancestry` does not read the source at
   all, and `calibrate-ancestry` does not re-gate the row. Where the resolve manifest's
   `assigned_ancestry` names the publication's super-population it stands, with
   `gate_reason = panel_frequencies`, which `ancestry.catalogue.assignment_method` reads as
   `source_trusted_no_af`. Without one the Analysis is Unassigned, for the same reason. A
   declared ancestry that is not one of the reference's super-populations is a controlled
   failure naming the Analysis.
5. **Its phenotype SD is `estimated_from_reference_maf`**, from the frequencies its file
   holds, since those are the panel's, in `resolve-analyses` and `estimate-phenotype-sd`
   alike. No declared reference is looked up: that needs an ancestry no fit established.
   The beta-distribution tier reads no frequency and is unchanged. A manifest that pairs
   `reference_panel` with `estimated_from_source_maf`, declared or defaulted, is refused.
6. **Validation refuses each contradiction** beside `reference_panel`: `eaf_orientation =
   passed`, `ancestry_assignment_method = af_assigned`, `original_sd_method =
   estimated_from_source_maf` (`analyses.eaf_source`). A build manifest row that pairs it
   with either of the last two is refused before any source is read.
7. **A splice keeps the column** from whichever side records it, the other side's rows
   blank. The answer proof holds those rows blank and sets the column aside on that side.
8. **BESD refuses `reference_panel`.** A BESD file's frequencies are its `.esi`'s, one per
   variant for every probe and checked once for the file (ADR 0067), so one probe's cannot
   be the panel's alone.
9. **The orientation check and its audit never read it.** It takes no place in the sample of
   variants another Analysis is checked over, so an ordinary Analysis's evidence does not
   depend on the panel Analyses beside it. A Ragged build notes, as its harvest registers
   variants, those only panel Analyses' admitted rows reach, and samples the rest by the
   rule it uses with none: over the variants admitted rows reach, before deduplication
   drops a conflicting pair. A build with no panel Analysis samples what it did before, and
   a mixed one makes no second pass over its records. `audit-eaf-orientation` reports it apart, as not
   checked. A resumed Hybrid build keeps the marker its checkpoint recorded. A Ragged build
   does not visit a panel Analysis's records to orient them, and takes it as storing a
   frequency when it has admitted rows. An Analysis added to a Hybrid is checked against
   SOURCE's EAF Baselines, which can include panel frequencies. That is sound: the added
   study's own frequencies are compared with a reference, as a reference-panel check
   does. The circular case, a panel Analysis checked against a panel, is never checked.
10. **Two meanings stay apart.** `provenance.eaf_orientation.method = reference_panel` says
   what a whole build's check compared against (an Increment's pin, ADR 0112 §3).
   `eaf_source = reference_panel` says whose one Analysis's frequencies are.

## What a manifest generator writes

For an Analysis whose frequencies are the LD panel's:

- `eaf_source = reference_panel`, in the build manifest and in the resolve manifest;
- `assigned_ancestry`, the publication's super-population, in the resolve manifest (and in a
  source manifest for `assign-ancestry`), blank where the publication gives none;
- `original_sd_method = estimated_from_reference_maf` for a quantitative Analysis whose SD is
  estimated from frequencies. `estimated_from_source_maf` is refused, and a blank method
  defaults to it for a quantitative Analysis, so a blank is refused too;
- `ancestry_assignment_method = source_trusted_no_af` where `assigned_ancestry` is given, and
  `unassigned` where it is not; never `af_assigned`, which is refused.

## Consequences

- An Analysis given the panel's frequencies is never certified by them. A Store built from
  such a manifest says, per Analysis, which frequencies are a study's.
- The registry writes what the section above lists for the Analyses #640 filled. The
  resolution record carries the
  declaration in its fingerprint only where it is `reference_panel`, so every other
  record's digest is unchanged and resumes.
- The Data API and `opengwasr` do not show the column yet (#609, point 5).
- Not done: checking a panel Analysis's effect direction against an independent study of
  the same trait (ADR 0046 §8) is the registry's, before the build.
- Not done: ADR 0046 §8 sets such an Analysis's observed MAF floor at 1%, not from the
  panel's frequencies. The engine derives every floor from the stored frequencies, and has
  no input that sets one; a declared MAF threshold of 1% keeps the derived floor at or above
  1%, but not at exactly 1%.
