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
     64.5/2047 = 0.0315. The block counts the pairs so filled in its `quantisation`
     (`unstored_far_pairs`);
   - **past `far_bp`, an unstored pair enters as 0 too** (owner ruling, 2 Dec 2026, superseding
     this ADR's first refusal of such a block): an unstored pair enters as 0 when nothing above
     the threshold is stored for it, and past `far_bp` nothing was stored because nothing was
     measured (Not Measured; Pan-UKB computed no r there). Its bound is not measured: only
     |r| ≤ 1 holds, so its error |E_ij| is at most |r_ij|, which may be far above 0.0315. The
     block counts these apart (`unmeasured_beyond_far_bp`), so a reader sees how much of its r̂
     is assumed rather than bounded;
   - takes `eigh` of r̂ = r + E (scipy, `driver="evr"`, overwriting r̂: a block holds r̂ and its
     eigenvectors, about 2.3–2.75 × r at its peak, measured). Each stored |E_ij| ≤ 1/(2s); each
     filled far pair's < (floor − 1/2)/s; each unmeasured pair's ≤ 1. So ‖E‖₂ ≤ ‖E‖_F ≤
     `error_bound`, and by Weyl each eigenvalue of r̂ is within it of r's, which are
     non-negative. An eigenvalue below −`error_bound` is refused: that r̂ is no rounding and
     filling of any correlation matrix. **The bound is necessary, not sufficient**: codes inside
     it need not come from any correlation matrix; and with u unmeasured pairs it is at least
     √(2u), so for the five blocks past `far_bp` it refuses nothing (chr1's is 6,680 against a
     largest eigenvalue of 409).
     A negative eigenvalue within it is set to 0, r̂'s nearest positive semi-definite matrix,
     and counted (`negative_eigenvalues`, `negative_mass`). That clipping is accepted because
     the store's r was computed from genotypes (Pan-UKB's from its samples' dosages), so it
     was a correlation matrix before it was rounded and filled; the check guards against a
     store that is not, not the clipping's size;
   - **the clipped mass is accepted and recorded per block** (owner ruling, 3 Dec 2026). The
     fill, not the rounding, is what clips: measured on real Pan-UKB EUR blocks (Consequences),
     the clipped mass is 8.2% of the trace on chr5's largest block (5/42,858,112-52,881,116,
     45,467 rows), 2.6% on the 13,548-row 7/57,315,276-63,654,184, and 0.1–0.2% on small or
     little-filled blocks. The UKB EUR blocks are kept as they are, not split to shrink the
     fill. Each block records the clipped mass's share of r̂'s trace beside its count and mass
     (`negative_mass_share`, required, as `unmeasured_beyond_far_bp` is), so #428's
     completion benchmark can judge whether it costs accuracy, block by block;
   - **counts a row's MAC by the copies the store's frequencies are over, as its provenance
     records them**: 2n on the autosomes and the PARs, n on Y and MT. On non-PAR X, a store
     built from genotypes (`source.kind` `genotypes`) records `males` and `females`, and the
     MAC is exact over 2·females + males (a male's one copy counted once, ADR 0109 D1).
     Pan-UKB's conversion records no sex split but its **frequency basis** (owner ruling, 2 Dec
     2026; #532 writes it in `source.description` as `frequency`: `basis`
     `dosage_mean_over_2n`, `n`, the producer's URL and commit): each frequency is mean dosage
     / 2 over its n samples, a male's X coded 0/2. A minor count D = min(f, 1 − f)·2n then
     counts each male's minor copy twice, so the true MAC lies in [D/2, D], and nothing
     recorded narrows it. **The MAC is D/2, the lower bound** (owner ruling, 3 Dec 2026): a
     row kept reaches the floor whoever carries its minor allele; a row whose minor copies are
     all females' is dropped below a true MAC of 100. On #519's non-PAR X blocks that drops
     61,776 rows the upper bound would keep, 9.0% of its 686,704 (Consequences). The basis
     must be `dosage_mean_over_2n` (#532's `FREQUENCY_BASES`) over the store's own n. A store
     that records neither a sex split nor a basis is refused on non-PAR X. **Its non-PAR X
     `EAF` is written as stored, on that basis, and recorded** (owner ruling, 3 Dec 2026): the
     source's record carries `non_par_x_eaf_basis` (`dosage_mean_over_2n`), which a completion
     repeats in its lineage. With F females at allele frequency p_F and M males at p_M, the
     dosage mean is (F·p_F + M·p_M)/n, weighting each male as a female, and the allele-copy
     frequency (ADR 0109 D4) is (2F·p_F + M·p_M)/(2F + M), weighting a male half; the two are
     the same allele frequency wherever p_F = p_M, so the value stands, and differ, by
     M·F·(p_M − p_F)/(n·(2F + M)), only where male and female frequencies differ. A count
     within one float32 step of the stored frequency (`np.spacing`, in copies) of a whole
     number is that number (`minor_allele_counts`): the cast to float32 moves a count by at
     most half that step, so an exact MAC of 50 at n = 665, stored as 49.9999975 copies, keeps
     the floor, and no count is moved further: rs61746802 (1:1,327,599, 49.90235 copies over
     Pan-UKB EUR's 2n, one step 3.1e-6) and X:3784297:C:G (99.988 copies, D/2 49.994) stay
     below it;
   - is refused past 46,340 rows (`LAPACK_ROWS`): LAPACK built with 32-bit integers, as the
     environment's is, addresses at most 2³¹ − 1 elements of one matrix.
3. **A composite** (`generate_composite`, parts of a source and its blocks) is refused before any
   block is read unless every source records the requested ancestry (`panel.ancestry`; a
   panel for EUR is generated from EUR's sources only), every source records the first's Byte
   Genome (naming both), and each source is given once. Of several parts, it is also refused
   unless no two blocks, of one source or two, overlap past the endpoint they share (ADR
   0072); a panel of one source keeps ADR 0114's behaviour and its regions file's blocks as
   given. A block across a ploidy boundary is the pre-pass's to refuse (6), named with every
   other block refused: `composite_parts` routes it to the Genotype Store rather than refuse
   it while routing. Each block's `source` indexes `sources`, so the
   manifest is each block's lineage, and the one gate covers the composite (ADR 0114 §2),
   checking each block's lineage by its source's kind: an LD Store block MUST record
   `quantisation` (`scale` the encoding admits, whole-number `unstored_far_pairs`,
   `unmeasured_beyond_far_bp` and `negative_eigenvalues`, finite non-negative
   `negative_mass` and `negative_mass_share`), and no other block may.
   `rules.ld` states each kind's method as done: for an LD Store, the near refusal, both
   zero fills with their bounds (|r| < 0.0315; none measured past `far_bp`) and the clipping
   recorded per block (`LD_FROM_STORED_R`).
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

6. **A pre-pass checks every block before any is decomposed** (owner ruling, 2 Dec 2026;
   `check_blocks`). After the composite's source checks, every block's span (one ploidy zone,
   of a composite's blocks as of one source's),
   its source's rows there (`block_rows`: a chromosome the source holds, CPRA keys, a copy
   count) and its rows at its MAC floor (no more than its source's `max_rows`, `LAPACK_ROWS`
   for an LD Store) are checked, and every block refused is named in one error, before any
   block's r is read. What only a block's r shows, a pair within `near_bp` with no r and an
   eigenvalue past the bound, is refused when that block is decomposed, the first in block
   order the error.

## Consequences

- On the Test Panel's 771 samples at ×2047, a 16-row block from the LD Store and from the
  Genotype Store have eigenvalues within ‖E‖₂ = 0.0013 of each other, each its own r's to 1e-10
  (`tests/ld/test_cpra_panel_ld_store.py`).
- **The EUR block set on real Pan-UKB EUR** (the 0.2.0 imports, whose rows, positions and
  frequencies #532's CPRA Store keeps; `scratch/539/real_fix2.py`, each count by the
  generator's own `minor_allele_counts`, frozen at e7f10fee). All 1,357 of the UKB
  panel's autosomal blocks are generated (not the 1,022 first stated): 184 have MAC ≥ 50 rows
  spanning past `near_bp`, 179 within `far_bp` and 5 past it, whose unmeasured pairs enter as 0:
  1/119,585,475-148,441,356 (the centromere: 22,310,838 of its 53,132,586 pairs, 42.0%),
  2/87,936,212-98,380,522 (21.5%), 5/42,858,112-52,881,116 (10.9%), 17/21,400,685-32,554,656
  (10.0%) and 20/22,799,227-31,989,284 (4.8%). They hold 20,206,431 rows at MAC ≥ 50, a
  median 14,400, at most 45,462 (5/42,858,112-52,881,116, 878 under `LAPACK_ROWS`; its r read
  over 54,031 rows, 21.7 GiB). #519's 85 non-PAR X blocks are generated at the lower-bound
  MAC: 83 hold rows (624,928 in all, at most 16,097), 2 are empty, 5 span past `near_bp` and
  none past `far_bp`; 61,776 rows whose bound is under 50 but whose count over 2n is not are
  dropped, rows the upper bound would keep (686,704). Rounding a count only within one float32
  step of its frequency (fix round 2) takes 3,752 autosomal rows and 65 X rows below the
  floor that the earlier tolerance, 0.1 copies over 2n, rounded up to it.
- **Real decompositions past `far_bp`** (`scratch/539/real_far_fill.py`, the generator's own
  fill and `correlation_eigensystem` from a frozen copy, 16 threads): chr1's centromere block
  (10,310 rows) fills its 22,313,929 unmeasured pairs, none between `near_bp` and `far_bp`, and
  clips 2,216 negative eigenvalues of mass 10.3 (of a trace of 10,310) in 33 s; its bound is
  6,680, 2.5 without the unmeasured pairs. The largest block, 5/42,858,112-52,881,116 (45,467
  rows as decomposed, at the earlier rounding: 5 more than it now keeps; r read over 54,031,
  21.7 GiB), fills 358,291,628 far pairs and 112,355,919 unmeasured
  ones, 45.5% of its 1,033,601,311 pairs, and decomposes in 1,992 s at a sampled peak of
  39.8 GiB over the process (under the schedule's 61 GiB); it clips 18,113 negative
  eigenvalues of mass 3,733, 8.2% of its trace, inside its bound (15,014; 844 without the
  unmeasured pairs), and keeps rank 26,823. **The clipped mass follows the far fill, not the
  unmeasured pairs**: 0.14% of the trace with no fill (chr22:22,943,803-24,009,620, 8,848
  rows), 0.2% with 4.4 million far pairs filled (9/37,684,756-43,269,938), 2.6% with 29.3
  million (7/57,315,276-63,654,184, within `far_bp`), and 0.1% for chr1's centromere, whose
  only fill is unmeasured pairs across it.
- **Cost, measured on app-dc3-ogws-p0** (one real block, chr22:22,943,803-24,009,620, 10,252
  rows, `scratch/539/real_evr.py`): `eigh` (evr) takes 150.5, 62.0, 39.8 and 33.5 s at 1, 4, 8
  and 16 BLAS threads, its peak 2.7 × r over the process. A 19,664-row block takes 231.4 s at 8
  threads, 18% under m³ scaling from the first. Run side by side at 4 threads, 8 copies take a
  median 108 s each and 24 copies 234 s: the node's memory bandwidth, shared with its other
  users, sets the pace. Scheduling the 1,440 blocks that hold rows in file order on those
  contended times (`scratch/539/schedule_estimate2.py`), `--jobs 24 --threads 4` takes about
  19.3 hours, with a simulated peak of 476 GiB (at most 765 GiB, were the 24 largest blocks in
  flight at once); `--jobs 8 --threads 4`, about 24.7 hours and 198 GiB (at most 327). The
  largest block alone takes about 2.6 hours at 8 × 4 and 5.7 at 24 × 4, at 61 GiB. The pre-pass
  reads every block's rows once more, about 100 s over all 1,442 (measured on the 0.2.0
  imports). The chr22 block has 2,402 negative eigenvalues, the least −0.051, inside
  its bound.
- **Reproducibility.** A panel's bytes, and so its #327 digest, are reproduced at the `--threads`
  it was made with; at others its eigenvectors' last bits differ.
- The `quantisation` record and `rules.regions` are additions within `cpra_native` 1.0.0: the
  gate checks `quantisation`'s shape where present and reads no other new field.
