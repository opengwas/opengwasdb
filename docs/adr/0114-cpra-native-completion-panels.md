# CPRA-native completion panels: generated once from CPRA sources, checked by one genome digest

**Status: Accepted (1 Dec 2026; revised in review, 2 Dec 2026).** Issue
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
   stored components and their variance share, and the rules below. It is an input of the panel's
   #327 digest, so the genome it names cannot change without the digest changing. The panel's
   #327 digest is what the generator reports and every completion records; it cannot sit inside
   the files it hashes.
2. **One identity check, before any block is read; refuse, never skip.** Dense and Ragged
   completion open the panel once (`ld_panel.open_cpra_panel`), whether or not any Analysis
   reaches a block: they refuse a panel whose recorded sequence digest is not the completion's Byte
   Genome's, naming both (`PanelGenomeMismatch`), refuse a CPRA-native panel to a 0.3 completion,
   and refuse a panel whose files are not the blocks its provenance declares (a declared block
   missing, a block undeclared, a table without its `.ldeig.npz`). A block is then read as written:
   no flip, no complement, no `no_reference`. A native table with no `cpra_panel.json` beside it, a
   block whose table and sidecar disagree, or whose archive lacks `values`, `vectors` or the
   sidecar, is refused when it is loaded, and one whose eigenvectors cannot be read when it is
   completed is refused too, never warned of and skipped.
3. **The join.** Dense and Ragged completion's union and source reads were already keyed by CPRA
   (Dense's `_source_rows_by_cpra` searches the Store's sorted CPRA sidecar; Ragged's
   `_block_source_keys` looks CPRAs up by key), so they take the panel's keys unchanged
   (`LDBlock.alids`, `flipped` all false), and a Store variant the panel does not hold is
   `off_panel` as before. The loader searches each block's own key sidecar for its table's keys,
   to prove the two agree. *Deviation, recorded on #535 (orchestrator, 2 Dec 2026):* the ticket's
   separate vectorised join was removed as a middle man; vectorising Ragged's lookup is out of
   scope.
4. **The generator** (`opengwasdb.ld.build.cpra_panel`, `opengwasdb ld panel`). A source meets the
   narrow `LdSource` protocol: its record, its sequence digest, a block's rows (CPRA, position,
   REF, ALT, ALT frequency, MAC over its called copies, its own floor, and n) and their
   standardised ALT dosages X (n x m, `XᵀX / n` their r). `GenotypeStoreSource` reads a CPRA
   Genotype Store only through ogquery's public reader: `variants`, `chromosome_samples` and
   `adjusted_dosages` (added for this ticket), so a block is read on its chromosome's own sample
   mask (#538) with the store's own PC adjustment. #539 adds an LD Store source beside it. For each
   block the generator:
   - refuses a block crossing a PAR boundary (ADR 0109 D4, `span_zone`);
   - drops rows below MAC 50 on the autosomes and X and below 10 on Y and MT (#428, #519), or
     below the source's own floor where that is higher; MAC is counted as the build counts it,
     `alleles.counts` giving the copies of the chromosome's recorded samples and sexes;
   - takes the eigensystem from the SVD of X / sqrt(n): the squared singular values are r's
     eigenvalues, the rank is at most n, and **no r is rounded, masked or set to zero**. A
     source's stored r (`pair_r`: quantised to its scale, NaN beyond its floors) is never read;
   - keeps the leading components `impute.components_for` counts for 0.99: the one search
     `ld_pca` truncates by and completion keeps at read.

   It checks no allele: its sources are CPRA-keyed and signed for ALT on the genome it records.
   Blocks are inclusive at both ends, as the regions files and every earlier panel cut them; an
   endpoint two blocks share is ceded to the block that starts there (ADR 0072), as now.
5. **The record.** A completion against a CPRA-native panel adds to `provenance.completion`
   `ld_panel_format`, `ld_panel_sequence_digest` and `ld_panel_sources` (each source, with its
   block count), read from the resolved panel root. `panel_indels.reference_from` is `cpra`, with
   every unplaced count 0. A Hybrid copies the three into its release record with the five #327
   fields.
6. **The validate rule** `completion.ld_panel_genome`: a completed release that records a
   CPRA-native panel (any of the three fields, or `reference_from` `cpra`) records all three, and
   its `ld_panel_sequence_digest` is its own `cpra_normal_form.sequence.digest`.

## Consequences

- A panel generated on another genome is refused when the completion opens it, before any block
  is read; a completed release that names one, or names none where it read a CPRA-native panel,
  fails validation. Today's loader skips such a panel's blocks silently: on the test fixture it
  finished "0 imputed, 6 off-panel missing".
- On a 30-row block with flips, indels and several components, the production imputer completes
  the CPRA-native block and the same eigensystem keyed on read to the same z and SE within 1e-9
  (`tests/test_cpra_panel_equivalence.py`): the on-read keying and flips and the native panel's
  keys agree.
- An earlier draft of this ADR took the LD from the source's stored r with unstored pairs set to
  zero. Review rejected it (2 Dec 2026): on real chr22 it took 918 components for 0.99 where the
  dosages need 504 (rank 654), zeroed 920,850 pairs up to |r| 0.179, and moved imputed z at all
  1,726 held-out sites (median |Δz| 0.080, at most 0.999). Zero is not missing (CONTEXT.md).
- The generator needs ogquery's `GenotypeReader.adjusted_dosages` and `chromosome_samples`, from
  the reader that also carries #538's per-chromosome masks.
- `docs/spec/store-format.md` §12.1, §13 and §13.3 and the §20.0 rule table describe the format.
