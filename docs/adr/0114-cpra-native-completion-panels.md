# CPRA-native completion panels: generated once from CPRA sources, checked by one genome digest

**Status: Accepted (1 Dec 2026; revised in review, 2 Dec 2026, twice).** Issue
[#535](https://github.com/opengwas/opengwasdb/issues/535), stage 4 of epic
[#526](https://github.com/opengwas/opengwasdb/issues/526). It supersedes
[ADR 0111](0111-ld-stores-take-the-cpra-identity.md) §6 ("Completion panels keep their files") for
every panel generated from now on. ADR 0111 §6's keying on read stays, untouched, for the panels
built before; it is deleted after the 0.4.0 cutover (#526 stage 7).

## Context

A completion of a 0.4.0 Store reads today's panels in their old spelling, a sorted id and an `EA`
column, and keys every row on every run: `to_cpra` against the Byte Genome, a flip where `EA` is
the CPRA's REF, and `no_reference` for an indel the panel declares no REF for (ADR 0111 §6). The
result is only as good as each row's `EA` label, and nothing checks the panel was made on the
release's genome. The owner ruled (1 Dec 2026, #535) that the panels are **replaced**: generated
from CPRA sources, a Genotype Store (HGDP+1kGP, #428) or an LD Store (Pan-UKB EUR, #532), both
keyed by CPRA and signed for ALT on one Byte Genome. Orientation is then fixed once, when the
panel is written (#526, Principles).

## Decision

1. **The format** (`opengwasdb.ld.format.cpra_panel`; spec §13.3). A panel keeps the directory
   layout completion reads (`<root>/<ancestry>/<chrom>/<start>-<end>.*`, spec §12.1), so the
   digest, the bound-input checks and the block plumbing are unchanged. Each block holds:
   - a table, `cpra`, `position`, `alt_frequency` (the CPRA store's `CPRA_COLUMNS` names), one row
     per CPRA in a 0.4.0 Variant Table's order;
   - in its `.ldeig.npz`: every eigenvalue of the block's ALT-signed LD, the eigenvectors that hold
     at least 0.99 of their mass (spec §13.1), and the rows' **CPRA key sidecar**, a 0.4.0 Store's
     layout (`ogquery.cpra_sidecar`), which must name the table's rows row for row.

   It has no `EA`, no sorted id and no indel-reference table. `<root>/<ancestry>/cpra_panel.json`
   records the format and version, the Byte Genome's sequence digest, each source Store (kind,
   id, path and digest: the SHA-256 of its provenance as canonical JSON, ADR 0106 §4's
   `provenance_sha256`, which a reserialised but equal record keeps), each block's source, rows,
   MAC drops, samples n, the source's MAC floor there and the floor applied, the rank of its LD,
   stored components and their variance share, its two files (each its size and SHA-256), and the
   rules below. It is the panel's **manifest**: every block and each file's #327 identity. It is
   itself an input of the panel's #327 digest, so the genome it names cannot change without the
   digest changing. The panel's #327 digest is what the generator reports and every completion
   records; it cannot sit inside the files it hashes.
2. **One gate, before any block is read; refuse, never skip.** Dense and Ragged completion
   resolve the panel root once and pass it through one gate (`ld_panel.open_cpra_panel`, run by
   `PanelIdentity.read` when the checkpoint is started or resumed), whether or not any Analysis
   reaches a block. The gate refuses, naming the first fault: a panel with no `cpra_panel.json`
   any of whose tables is in the native format; a recorded sequence digest that is not the
   completion's Byte Genome's, naming both (`PanelGenomeMismatch`), checked before any block file
   is read or hashed; a CPRA-native panel given to a 0.3 completion; and input files (spec §12.1)
   that are not exactly the files the manifest records, or one whose size or SHA-256 is not the
   recorded one. The panel's #327 digest is computed from the same hashes. A block is then read
   as written: no flip, no complement, no `no_reference`; the loader checks nothing the gate
   proved. A block whose eigenvectors cannot be read when it is completed is refused, never warned
   of and skipped. *Revised (2 Dec 2026, second review):* the loader had refused malformed panels
   case by case, and each review found a case it missed (a missing manifest with a missing archive
   skipped; a truncated archive or a replaced key sidecar accepted; Ragged reading nothing). One
   digest check covers every byte.
3. **The join.** Dense and Ragged completion's union and source reads were already keyed by CPRA
   (Dense's `_source_rows_by_cpra` searches the Store's sorted CPRA sidecar; Ragged's
   `_block_source_keys` looks CPRAs up by key), so they take the panel's keys unchanged
   (`LDBlock.alids`, `flipped` all false), and a Store variant the panel does not hold is
   `off_panel` as before. The generator writes each block's key sidecar from the table's own keys,
   and the gate's digests prove both files are still those. *Deviation, recorded on #535 (orchestrator, 2 Dec 2026):* the ticket's
   separate vectorised join was removed as a middle man; vectorising Ragged's lookup is out of
   scope.
4. **The generator** (`opengwasdb.ld.build.cpra_panel`, `opengwasdb ld panel`). A source meets the
   narrow `LdSource` protocol: its record, its sequence digest, a block's rows (CPRA, position,
   REF, ALT, ALT frequency, MAC over its called copies, its own floor, and n) and their
   standardised ALT dosages X (n x m, `XᵀX / n` their r). `GenotypeStoreSource` reads a one-Store
   Genotype Store of format 0.3.0 or later (#538) only through ogquery's public reader:
   `variants`, `chromosome_samples`, and `dosages`, `chromosome_iids` and `adjusted_dosages`
   (added for this ticket), so a block is read on its chromosome's own sample mask with the
   store's own PC adjustment. It refuses an older store, naming its format, and ogquery's reads
   refuse one too: before 0.3.0 rows are signed for A1 and every chromosome is read from one
   sample axis. (The interim 0.2.0 EUR Store is not a source: the owner dropped it on 2 Dec 2026,
   EUR being rebuilt as one Store under #538.) #539 adds an LD Store source beside it. For each
   block the generator:
   - refuses a block crossing a PAR boundary (ADR 0109 D4, `span_zone`);
   - drops rows below MAC 50 on the autosomes and X and below 10 on Y and MT (#428, #519), or
     below the source's own floor where that is higher; MAC is counted as the build counts it,
     `alleles.counts` over the row's decoded calls (`GenotypeReader.dosages`) and the sexes the
     store's psams give its chromosome's samples (`chromosome_iids`), so a dosage count of 49.75
     misses a floor of 50, as in the build's own filter;
   - takes the eigensystem from the SVD of X / sqrt(n): the squared singular values are r's
     eigenvalues, the rank is at most n, and **no r is rounded, masked or set to zero**. A
     source's stored r (`pair_r`: quantised to its scale, NaN beyond its floors) is never read;
   - keeps the leading components `impute.components_for` counts for 0.99: the one search
     `ld_pca` truncates by and completion keeps at read.

   It keeps the source's row order (a 0.4.0 Variant Table's), checks no allele (its sources are
   CPRA-keyed and signed for ALT on the genome it records), and builds the panel in a staged
   group of its own (`store.open.staged_named_group`), published whole, so concurrent builds never
   share a directory.
   Blocks are inclusive at both ends, as the regions files and every earlier panel cut them; an
   endpoint two blocks share is ceded to the block that starts there (ADR 0072), as now.
5. **The record.** A completion against a CPRA-native panel adds to `provenance.completion`
   `ld_panel_format`, `ld_panel_sequence_digest` and `ld_panel_sources` (each source, with its
   block count), from the manifest the gate verified, carried in the checkpoint: never read again
   through the caller's path, which may since name another panel. `panel_indels.reference_from`
   is `cpra`, with every unplaced count 0. A Hybrid copies the three into its release record with the five #327
   fields.
6. **The validate rule** `completion.ld_panel_genome`: a completed release that records a
   CPRA-native panel (any of the three fields, or `reference_from` `cpra`) records the five #327
   fields and all three, each source with a SHA-256 digest, and its `ld_panel_sequence_digest` is
   its own `cpra_normal_form.sequence.digest`.

## Consequences

- A panel generated on another genome is refused when the completion opens it, before any block
  is read; a completed release that names one, or names none where it read a CPRA-native panel,
  fails validation. Today's loader skips such a panel's blocks silently: on the test fixture it
  finished "0 imputed, 6 off-panel missing".
- On a 30-row block with flips, indels and several components, the production imputer completes
  the CPRA-native block and the same eigensystem keyed on read to the same z and SE within 1e-9
  (`tests/test_cpra_panel_equivalence.py`). Completing one 0.4.0 Store through both paths' own
  joins gives the same stored value at all eight unobserved rows: the on-read keying and flips
  and the native panel's keys agree.
- An earlier draft of this ADR took the LD from the source's stored r with unstored pairs set to
  zero. Review rejected it (2 Dec 2026): on real chr22 it took 918 components for 0.99 where the
  dosages need 504 (rank 654), zeroed 920,850 pairs up to |r| 0.179, and moved imputed z at all
  1,726 held-out sites (median |Δz| 0.080, at most 0.999). Zero is not missing (CONTEXT.md).
- The generator needs ogquery's `GenotypeReader.adjusted_dosages`, `dosages`,
  `chromosome_iids` and `chromosome_samples`, from the reader that also carries #538's
  per-chromosome masks; a pre-0.3.0 Genotype Store cannot make a panel.
- Opening a panel hashes every file once, as the #327 digest already did. A panel keyed on read
  also has each table's first line read, to refuse a native table without its manifest.
- `docs/spec/store-format.md` §12.1, §13 and §13.3 and the §20.0 rule table describe the format.
