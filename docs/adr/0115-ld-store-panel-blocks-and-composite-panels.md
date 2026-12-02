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
   ogquery's `StoreReader` (`chromosome_range`, `rows_in`, `variants`, `loci_of`, `region_r`):
   - **a chromosome the store does not hold is refused** (`chromosome_range`), naming the
     block, never generated as a block with no rows;
   - **within `near_bp` every pair must be stored**: a pair there with no r (NaN) is refused,
     naming both rows, never set to 0;
   - **between `near_bp` and `far_bp`, an unstored pair enters as 0** (owner ruling, 2 Dec
     2026). The store holds a pair past `near_bp` only where its code reaches
     `far_code_floor` (ld-store §5): Pan-UKB EUR's 65 at scale 2047, its `t_far` r² ≥ 0.001, so
     a pair it holds has |r̂| ≥ 65/2047 = 0.0318 and one it does not has |code| ≤ 64, |r| below
     64.5/2047 = 0.0315. The block counts the pairs so filled in its lineage, beside
     `quantisation` (`unstored_far_pairs`);
   - **a block whose rows lie more than `far_bp` apart is refused**, naming it, before any r is
     read: past `far_bp` the store measured nothing (Not Measured), and nothing is filled;
   - takes `eigh` of r̂ = r + E (scipy, `driver="evr"`, overwriting r̂: a block holds r̂ and its
     eigenvectors, about 2.3–2.75 × r at its peak, measured). Each stored |E_ij| ≤ 1/(2s); each
     filled one < (floor − 1/2)/s. So ‖E‖₂ ≤ ‖E‖_F ≤ `error_bound`, and by Weyl each eigenvalue
     of r̂ is within it of r's, which are non-negative. An eigenvalue below −`error_bound` is
     refused: that r̂ is no rounding and filling of any correlation matrix. **The bound is
     necessary, not sufficient**: codes inside it need not come from any correlation matrix.
     A negative eigenvalue within it is set to 0, r̂'s nearest positive semi-definite matrix,
     and counted (`negative_eigenvalues`, `negative_mass`). That clipping is accepted because
     the store's r was computed from genotypes (Pan-UKB's from its samples' dosages), so it
     was a correlation matrix before it was rounded and filled; the check guards against a
     store that is not, not the clipping's size;
   - **counts a row's MAC by the copies the store's frequencies are over, as its provenance
     records them**: 2n on the autosomes and the PARs, n on Y and MT, and on non-PAR X, for a
     store built from genotypes (`source.kind` `genotypes`) recording `males` and `females`,
     2·females + males (a male's one copy counted once, ADR 0109 D1). A store that records no
     sex split, as Pan-UKB's import does (`ld_matrix`, its frequencies dosage/2 averaged over
     every sample, a male's X coded 0/2), has no X basis, and its non-PAR X blocks are refused.
     A MAC within the stored float32 frequency's precision of a whole number is that number
     (`minor_allele_counts`), so an exact MAC of 50 at n = 665, stored as 49.9999975 copies,
     keeps the floor;
   - is refused past 46,340 rows (`LAPACK_ROWS`): LAPACK built with 32-bit integers, as the
     environment's is, addresses at most 2³¹ − 1 elements of one matrix.
3. **A composite** (`generate_composite`, parts of a source and its blocks) is refused before any
   block is read unless every source records the requested ancestry (`panel.ancestry`; a
   panel for EUR is generated from EUR's sources only), every source records the first's Byte
   Genome (naming both), and each source is given once. Of several parts, it is also refused
   unless every block lies in one ploidy zone and no two blocks, of one source or two, overlap
   past the endpoint they share (ADR 0072); a panel of one source keeps ADR 0114's behaviour
   and its regions file's blocks as given. Each block's `source` indexes `sources`, so the
   manifest is each block's lineage, and the one gate covers the composite (ADR 0114 §2),
   checking each block's lineage by its source's kind: an LD Store block MUST record
   `quantisation` (`scale` the encoding admits, whole-number `unstored_far_pairs` and
   `negative_eigenvalues`, finite non-negative `negative_mass`), and no other block may.
   `composite_parts` is the EUR split (`ld_store_holds`); `opengwasdb ld panel` takes
   `--ld-store`, alone or with `--genotypes` for the composite. `rules.regions` records each
   regions file, its SHA-256 from the same one read of its bytes its blocks are parsed from
   (`read_regions`).
4. **The EUR composite's blocks** (owner ruling, 2 Dec 2026): the autosomes take the UKB EUR
   panel's blocks, those of the panel being replaced
   (`/data/opengwasdb/reference/ld/EUR/<chrom>/<start>-<end>.*`). It has no regions file, so
   one is derived from its block files' names by a generator this package ships,
   `python -m opengwasdb.ld.build.panel_regions PANEL_DIR OUT` (`chr start end`, autosomes in
   order, blocks by start; a missing autosome, a stray directory or a malformed name refused).
   Over that directory it writes 1,357 blocks, SHA-256
   `1cedc7890f4c0819fab8ff6f7e228d120cf52b612a6f7e12b21b51de16abfd2e`, each adjacent pair
   sharing its endpoint, none apart. Non-PAR X, PAR1, PAR2, Y and MT keep #519's file
   (`make_non_autosomal_regions`, SHA-256 `1ad80ecf…`): the UKB panel is autosomal. The two
   together pass the composite's overlap and ploidy checks.
5. **Blocks decompose in parallel** (owner ruling, 2 Dec 2026): `jobs` (`Jobs`, `--jobs`)
   generates that many blocks at once, each in a worker process of its own, each block's
   decomposition on `--threads` BLAS threads. They are processes, not threads: scipy's `eigh`
   holds Python's lock (measured: four on four threads take four times one), and numpy's,
   which does not, needs a 2m² workspace past LAPACK's 32-bit limit for the largest blocks.
   Workers are spawned and open each source again from its location, refused unless it records
   the provenance digest the caller's does, and a source made from a reader of the caller's
   own is refused (it could not be reopened as it is). Records keep block order; the first
   refused block, in that order, is the error. Peak memory is the blocks in flight. A
   decomposition's last bits follow its BLAS threads, so a panel is reproduced, byte for byte
   and digest for digest, at the `--threads` it was made with (tested: two workers at one
   thread give the in-process panel's digest).

## Consequences

- On the Test Panel's 771 samples at ×2047, a 16-row block from the LD Store and from the
  Genotype Store have eigenvalues within ‖E‖₂ = 0.0013 of each other, each its own r's to 1e-10
  (`tests/ld/test_cpra_panel_ld_store.py`).
- **The EUR block set on real Pan-UKB EUR** (the 0.2.0 import, whose rows and positions #532's
  CPRA Store keeps; `scratch/539/real_spans3.py`). Of the UKB panel's 1,357 autosomal blocks
  (not the 1,022 first stated), 184 have MAC ≥ 50 rows spanning past `near_bp`: 179 within
  `far_bp`, generated with far pairs filled, and **5 past `far_bp` (8,032,456), refused**:
  1/119,585,475-148,441,356, 2/87,936,212-98,380,522, 5/42,858,112-52,881,116,
  17/21,400,685-32,554,656 and 20/22,799,227-31,989,284. The other 1,352 hold a median 14,400
  rows at MAC ≥ 50, at most 38,727 (2/186,097,359-192,116,616, its r read over 45,396 rows,
  15.4 GiB). #519's 85 non-PAR X blocks (2 empty, 5 past `near_bp`, none past `far_bp`) are
  refused as a whole: the import records no sex split.
- **Cost, measured on app-dc3-ogws-p0** (one real block, chr22:22,943,803-24,009,620, 10,252
  rows, `scratch/539/real_evr.py`): `eigh` (evr) takes 150.5, 62.0, 39.8 and 33.5 s at 1, 4, 8
  and 16 BLAS threads, its peak 2.7 × r over the process. A 19,664-row block takes 231.4 s at 8
  threads, 18% under m³ scaling from the first. Run side by side at 4 threads, 8 copies take a
  median 108 s each and 24 copies 234 s: the node's memory bandwidth, shared with its other
  users, sets the pace. Scheduling the 1,352 blocks in file order on those contended times
  (`scratch/539/schedule_estimate*.py`), `--jobs 24 --threads 4` takes about 19 hours, with a
  simulated peak of 476 GiB (at most 696 GiB, were the 24 largest blocks in flight at once);
  `--jobs 8 --threads 4`, about 25 hours and 195 GiB (at most 272). Uncontended, the first
  would be 5 hours. The chr22 block has 2,402 negative eigenvalues, the least −0.051, inside
  its bound.
- **Reproducibility.** A panel's bytes, and so its #327 digest, are reproduced at the `--threads`
  it was made with; at others its eigenvectors' last bits differ.
- The `quantisation` record and `rules.regions` are additions within `cpra_native` 1.0.0: the
  gate checks `quantisation`'s shape where present and reads no other new field.
