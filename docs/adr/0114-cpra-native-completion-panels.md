# CPRA-native completion panels: generated once from CPRA sources, checked by one genome digest

**Status: Accepted (1 Dec 2026).** Issue [#535](https://github.com/opengwas/opengwasdb/issues/535),
stage 4 of epic [#526](https://github.com/opengwas/opengwasdb/issues/526). It supersedes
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
   - a table, `cpra`, `position`, `alt_frequency` (the CPRA store's `key_columns` names), one row
     per CPRA in a 0.4.0 Variant Table's order;
   - in its `.ldeig.npz`: every eigenvalue of the block's ALT-signed LD, the eigenvectors that hold
     at least 0.99 of their mass (spec §13.1), and the rows' **CPRA key sidecar**, a 0.4.0 Store's
     layout (`ogquery.cpra_sidecar`), which must name the table's rows row for row.

   It has no `EA`, no sorted id and no indel-reference table. `<root>/<ancestry>/cpra_panel.json`
   records the format and version, the Byte Genome's sequence digest, each source Store (kind,
   id, the sha256 of its root `zarr.json`, path), each block's source, rows, MAC drops, stored
   components and their variance share, and the rules below. It is an input of the panel's #327
   digest, so the genome it names cannot change without the digest changing. The panel's #327
   digest is what the generator reports and every completion records; it cannot sit inside the
   files it hashes.
2. **One identity check.** Completion compares the panel's recorded sequence digest with the
   completion's Byte Genome (`ld_panel.require_panel_genome`) and refuses a mismatch, naming both
   (`PanelGenomeMismatch`). It refuses a CPRA-native panel to a 0.3 completion, which keys by ALID.
   Nothing else about a row is checked or changed: no flip, no complement, no `no_reference`.
   A block whose files are missing or whose table and sidecar disagree is refused, never skipped.
3. **The join.** A Store CPRA finds its panel row by `searchsorted` over the block's sorted key
   sidecar (`completion.panel_join.join_by_cpra`); one it does not find is off the panel, counted
   as `off_panel` as before. The loader joins the table's keys to its own sidecar to prove they
   agree. Dense and Ragged completion's union and source reads were already keyed by CPRA, so they
   take the panel's keys unchanged (`LDBlock.alids`, `flipped` all false).
4. **The generator** (`opengwasdb.ld.build.cpra_panel`, `opengwasdb ld panel`). A source meets the
   narrow `LdSource` protocol: its record, its sequence digest, a block's rows (CPRA, position,
   REF, ALT, ALT frequency, MAC where it counts copies, and its own floor) and their ALT-signed r.
   `GenotypeStoreSource` reads a CPRA Genotype Store only through ogquery's public reader
   (`GenotypeReader.variants`, `pair_r`), so a per-chromosome sample set (#538) applies without
   change here. #539 adds an LD Store source beside it. For each block the generator:
   - refuses a block crossing a PAR boundary (ADR 0109 D4, `span_zone`);
   - drops rows below MAC 50 on the autosomes and X, keeping MAC ≥ 10 on Y and MT (#428, #519),
     where a source's own floor is lower than the panel's; both floors are recorded;
   - takes r as the source stores it, an r it does not store (below its far floor, or beyond
     `far_bp`) as 0;
   - eigendecomposes with completion's `ld_pca` (one owner of the decomposition) and keeps the
     leading components `ld_panel.components_for` counts for 0.99 (the owner of truncation at
     read, extracted from `load_ld_eigenvectors`).

   It checks no allele: its sources are CPRA-keyed and signed for ALT on the genome it records.
   Blocks are inclusive at both ends, as the regions files and every earlier panel cut them; an
   endpoint two blocks share is ceded to the block that starts there (ADR 0072), as now.
5. **The record.** A completion against a CPRA-native panel adds to `provenance.completion`
   `ld_panel_format`, `ld_panel_sequence_digest` and `ld_panel_sources` (each source, with its
   block count). `panel_indels.reference_from` is `cpra`, with every unplaced count 0.
6. **The validate rule** `completion.ld_panel_genome`: a completed release that records
   `ld_panel_sequence_digest` records its own `cpra_normal_form.sequence.digest`.

## Consequences

- A panel generated on another genome is refused at the first block read, and a completed
  release that names one fails validation. Today's loader skips such a panel's blocks silently,
  finishing with every Store variant `off_panel`: measured on the test fixture, "0 imputed, 6
  off-panel missing" where the CPRA-native loader imputes 2.
- On a fixture, completing against the CPRA-native panel and against the on-read path, with the
  same rows and the same LD, imputes the same z, SE and EAF at every placed variant
  (`tests/test_cpra_panel_completion.py`): the key join and the flip path agree.
- The generator holds a block's whole r (`pair_r`) and eigendecomposes it with `eigh`, so a
  block of n rows costs O(n²) memory and O(n³) time. HGDP+1kGP EUR's largest chr22 block holds
  49,030 rows (19 GB of r). A thin SVD of the adjusted dosages would need ogquery to expose a
  block's unit residual vectors, which its public reader does not.
- A Hybrid copies only the five #327 fields from its Dense Component (`completion.manifest.
  panel_fields`); it does not yet repeat the lineage.
- `docs/spec/store-format.md` §12.1, §13 and §13.3 and the §20.0 rule table describe the format.
