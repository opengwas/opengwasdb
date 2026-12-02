# A completion panel's blocks from an LD Store's stored r, and a panel composed of several sources

**Status: Proposed (2 Dec 2026).** Issue [#539](https://github.com/opengwas/opengwasdb/issues/539),
stage 5 (EUR) of epic [#526](https://github.com/opengwas/opengwasdb/issues/526). It extends
[ADR 0114](0114-cpra-native-completion-panels.md) §4 (the generator), whose format, manifest and
one gate it keeps.

## Context

The owner ruled (1 Dec 2026, #535, #539) that the EUR completion panel is a **composite**: the
autosomes and non-PAR X from the Pan-UKB EUR LD Store, converted to CPRA once (#532); PAR1, PAR2,
Y and MT from the HGDP+1kGP EUR Genotype Store (#538). Each block records its source Store (kind,
id, digest); every source shares the release's Byte Genome, a mismatch refused; no block mixes
sources or crosses a PAR boundary (ADR 0109 D4). Pan-UKB's genotypes are not ours to hold, so its
panel blocks can come only from the r the LD Store stores: within `near_bp` (3 Mb) every pair,
quantised to 1/2047 (ld-store §3, §4); beyond it only the Far Pairs, the rest the Bound.

ADR 0114's review rejected LD taken from a store's rounded, masked r *where the dosages exist*
(918 components for 0.99 where 504 sufficed on chr22). An LD Store has no dosages, and its r is
unmasked inside the Near Band, so the rejection's two causes are one here: the rounding, whose
size the store records.

## Decision

1. **A source gives its block's eigensystem** (`LdSource.eigensystem`, returning `BlockLd`), not
   its dosages. A dosage source's is the SVD of its standardised dosages (`DosageSource`, ADR 0114
   §4, unchanged). Each source states its method (`ld_from`), recorded in `rules.ld` by kind.
2. **An LD Store block** (`opengwasdb.ld.build.ld_store_source.LdStoreSource`), read through
   ogquery's `StoreReader` (`rows_in`, `variants`, `loci_of`, `region_r`):
   - is refused when its rows lie more than `near_bp` apart, before any r is read, and when any
     pair among them has no stored r (NaN), naming the first pair: never set to 0;
   - takes `eigh` of the stored r̂ = r + E, each |E_ij| ≤ 1/(2s). By Weyl each eigenvalue of r̂
     is within ‖E‖₂ ≤ m/(2s) of r's, which are non-negative; so a negative eigenvalue past float
     error is the quantisation's. It is set to 0 (r̂'s nearest positive semi-definite matrix) and
     the block records `quantisation`: `r_scale`, `negative_eigenvalues`, `negative_mass`. An
     eigenvalue below −m/(2s) is no quantisation: that r̂ is no correlation of any samples, and
     is refused;
   - counts a row's MAC as its stored ALT frequency over 2n copies (n = `panel.n`; on non-PAR X
     only when the store codes a male's copy 0/2, otherwise refused), n on Y and MT. An LD Store
     holds no calls, so no other count exists; Pan-UKB's frequencies are of imputed dosages, so a
     MAC is not a whole number there either.
3. **A composite** (`generate_composite`, parts of a source and its blocks) is refused before any
   block is read unless every source records the first's Byte Genome (naming both), each source
   is given once, every block lies in one ploidy zone, and no two blocks, of one source or two,
   overlap past the endpoint they share (ADR 0072). Each block's `source` indexes `sources`, so
   the manifest is each block's lineage, and the one gate covers the composite unchanged
   (ADR 0114 §2). `composite_parts` is the EUR split (`ld_store_holds`); `opengwasdb ld panel`
   takes `--ld-store`, alone or with `--genotypes` for the composite. `rules.regions` records
   each regions file read, with its SHA-256, so a panel names its blocks' definitions (#519's
   X, Y and MT blocks: `make_non_autosomal_regions`, SHA-256 `1ad80ecf…`).

## Consequences

- On the Test Panel's 771 samples at ×2047, a 16-row block from the LD Store and from the
  Genotype Store have eigenvalues within ‖E‖₂ = 0.0013 of each other, each its own r's to 1e-10
  (`tests/ld/test_cpra_panel_ld_store.py`).
- **Real Pan-UKB EUR does not fit the Near Band rule as blocked today.** Over the 0.2.0 import
  (positions as #532 keeps them), the HGDP+1kGP EUR blocks and #519's non-PAR X blocks give
  1,442 blocks, 189 of whose MAC ≥ 50 rows span past 3 Mb (5 on X), each of which this generator
  refuses; the UKB EUR panel's own 1,357 block bounds give 184. Median 13,910 rows a block, at
  most 45,458 (15.4 GiB of float64 r). One real block, chr22:22,943,803-24,009,620 (10,252 rows),
  read whole (`region_r` 1.4 s, no pair missing) and decomposed in 27.9 s at 4 BLAS threads, has
  2,402 negative eigenvalues, the least −0.051, inside its bound of 2.50; scaled by m³ the whole
  set is about 51 hours at that rate. Which blocks the EUR composite's autosomes use, and how a
  wide one is split, is the owner's (#539 report).
- The `quantisation` record and `rules.regions` are additions within `cpra_native` 1.0.0: the
  gate checks `quantisation`'s shape where present and reads no other new field.
