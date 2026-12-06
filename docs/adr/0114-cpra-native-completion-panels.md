# CPRA-native completion panels: generated once from CPRA sources, checked by one genome digest

**Status: Accepted (1 Dec 2026; revised in review, 2 Dec 2026, three times).** Issue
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
   records; it cannot sit inside the files it hashes. Each block's `variance` is required, and
   `rules.stored_variance`.
2. **One gate, before any block is read; refuse, never skip.** Dense and Ragged completion
   resolve the panel root once and pass it through one gate (`ld_panel.open_cpra_panel`, run by
   `PanelIdentity.read` when the checkpoint is started or resumed), whether or not any Analysis
   reaches a block. The gate is the only place a panel's #327 digest is computed:
   `panel_digest`, a Hybrid Increment's preflight, the observed-view check, the generator and
   `opengwasdb ld-panel-digest` (which takes `--byte-genome` for a native panel) all go through
   it. Before any block file is read or hashed it refuses: a panel with no `cpra_panel.json` any
   of whose tables is in the native format (each table's header is read, nothing hashed); a
   manifest of another ancestry than the one asked for; a recorded sequence digest that is not
   the completion's Byte Genome's, naming both (`PanelGenomeMismatch`); and a CPRA-native panel
   given to a 0.3 completion. It then refuses input files (spec §12.1) that are not exactly the
   files the manifest records, or one whose size or SHA-256 is not the recorded one; and a block
   that is not the block the manifest declares, though its bytes hash as recorded (a manifest can
   be rewritten to match a broken archive): its table's rows, a key sidecar equal to the one its
   keys encode to, `components` eigenvectors of its rows, and components holding the recorded
   `variance` of the eigenvalue mass, at least `stored_variance`
   (`cpra_panel.block_contract_problem`). The first fault is named. *Ruling (#535 brief 535c, 2 Dec
   2026):* a manifest rewritten consistently to match damaged files (reordered eigenpairs, a
   header-only archive) changes the panel digest, and the 0.4.0 recipes pin that digest
   (opengwas/opengwasdb-stores#576); completion refuses a panel whose digest is not the pinned
   one, so the gate does not re-derive an archive's content beyond the declared contract.
   The gate reads the manifest whole on every open, parses those bytes and records their hash in
   the digest; nothing of it is cached. It compares the genome once per join, and returns the
   inventory it verified (`OpenedPanel`), which carries that result: the root, resolved once,
   the ancestry asked for (a link to a directory of another name is still that ancestry's
   panel), the digest and the verified manifest. A native panel's chromosomes and blocks are
   the ones that manifest declares (`panel_tables`, `panel_chromosomes`), never what the
   directory holds by then, read under the root the gate resolved, never resolved again (a
   link that named it, retargeted since, still lists that inventory), and given only for the
   ancestry the gate opened; a declared file missing when it loads is refused. A table is native
   by its CPRA columns (`cpra`, `alt_frequency`) in any order, so a damaged one with them
   reordered is still refused without its manifest. `load_block` loads a
   native block only with that inventory, which every production caller passes (Dense's and
   Ragged's planners and workers, `cpra_blocks`, the observed-view check); a native table,
   known from its header or its panel's manifest before it is parsed, is refused to a caller
   without one, never returned as no block. Each file a load opens, the table in `load_block`
   and the archive in `load_ld_eigenvectors`, is hashed as it is read against the verified
   manifest, so a file replaced after the gate, its manifest untouched, is refused; there is no
   per-process cache of gate results. A block whose truncation needs more components than it
   stores is refused. A Hybrid Increment's preflight binds the panel's inputs and gates it once
   under them (`bound_cpra_panel`); its Dense Component reads under that same binding with that
   inventory, so retargeting the caller's path between the two reads nothing else: a link at
   the panel's root was resolved by the gate, and through one at its ancestry the files the
   inventory names are gone, so the run is refused. A block is
   read as written: no flip, no complement, no
   `no_reference`. A block whose eigenvectors cannot be read when it is completed is refused,
   never warned of and skipped. *Revised (2 Dec 2026, second review):* the loader had refused malformed panels
   case by case, and each review found a case it missed (a missing manifest with a missing archive
   skipped; a truncated archive or a replaced key sidecar accepted; Ragged reading nothing). One
   digest check covers every byte. *Revised (2 Dec 2026, third review):* a digest check alone let
   a manifest rewritten to hash a one-of-five-vector archive through, and three callers hashed a
   panel before the gate ran. *Revised (2 Dec 2026, final review):* the gate's results were
   cached per process by the manifest's stamp, so an archive swapped after the gate was read
   unchecked, and a direct load of a native table whose manifest and archive were both gone
   returned no block; the cache is gone, loads hash what they open, and a native load needs the
   gate's inventory. *Revised (2 Dec 2026, 535c review):* the manifest itself was still cached by
   its stamp, so a same-size edit with its mtime kept was read stale; blocks were listed from the
   live directory, so a deleted table was passed over; another ancestry's inventory loaded its
   blocks; and the genome was compared at every block load. The manifest is read per open, the
   blocks are the manifest's, the ancestry is checked against the inventory, and the genome once.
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
   refuse one too: before 0.3.0 a store has no per-chromosome sample masks, so every chromosome is
   read from one sample axis, and its reader cannot name a mask's IIDs, so the sexes a
   chromosome's calls are counted on. (The interim 0.2.0 EUR Store is not a source: the owner dropped it on 2 Dec 2026,
   EUR being rebuilt as one Store under #538.) #539 adds an LD Store source beside it, and panels
   composed of several sources ([ADR 0115](0115-ld-store-panel-blocks-and-composite-panels.md)). For each
   block the generator:
   - refuses a block crossing a PAR boundary (ADR 0109 D4, `span_zone`);
   - drops rows below MAC 50 on the autosomes and X and below 10 on Y and MT (#428, #519), or
     below the source's own floor where that is higher; MAC is counted as the build counts it,
     `alleles.counts` over the row's decoded calls (`GenotypeReader.dosages`) and the sexes every
     fileset's psam gives, as the build reads them (`passes.plan`), selected to its chromosome's
     samples (`chromosome_iids`), so a dosage count of 49.75 misses a floor of 50, as in the
     build's own filter;
   - takes the eigensystem from the SVD of X / sqrt(n): the squared singular values are r's
     eigenvalues, the rank is at most n, and **no r is rounded, masked or set to zero**. A
     source's stored r (`pair_r`: quantised to its scale, NaN beyond its floors) is never read;
   - keeps the leading components `impute.components_for` counts for 0.99: the one search
     `ld_pca` truncates by and completion keeps at read.

   It keeps the source's row order (a 0.4.0 Variant Table's), checks no allele (its sources are
   CPRA-keyed and signed for ALT on the genome it records), and builds the panel in a staged
   group of its own (`store.open.staged_named_group`), so concurrent builds never share a
   directory, opens it there through the gate as the ancestry it generates (`open_cpra_panel_at`),
   and publishes it whole only once the gate passes it: a panel the gate refuses is never left
   at the destination.
   Blocks are inclusive at both ends, as the regions files and every earlier panel cut them; an
   endpoint two blocks share is ceded to the block that starts there (ADR 0072), as now.
5. **The record.** A completion against a CPRA-native panel adds to `provenance.completion`
   `ld_panel_format`, `ld_panel_sequence_digest` and `ld_panel_sources` (each source, with its
   block count), from the manifest the gate verified, carried in the checkpoint
   (`ld_panel_lineage`): never read again through the caller's path, which may since name another
   panel, and never defaulted. A resume whose checkpoint records no lineage, or another than the
   gate's, is refused (an on-read panel's checkpoint written before the key records `{}`).
   `panel_indels.reference_from` is `cpra`, with every unplaced count 0, though a Ragged run reads
   no block. A Hybrid copies the three into its release record with the five #327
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
- Opening a panel hashes every file once, as the #327 digest already did, and reads each native
  block's table, eigenvalues, key sidecar and the eigenvectors' header (not the vectors) to hold
  it to its contract; a load hashes each file it opens again, from the bytes it parses. A panel keyed on read has each table's first line
  read before any file is hashed, to refuse a native table without its manifest.
- A block keyed on read whose stored eigenvectors cannot reach the requested truncation is still
  warned of and completed with what it stores (`test_dense_completion`); a native block is
  refused. Refusing the legacy case too (spec §13.1 says to surface it) is a separate decision.
- `docs/spec/store-format.md` §12.1, §13 and §13.3 and the §20.0 rule table describe the format.
