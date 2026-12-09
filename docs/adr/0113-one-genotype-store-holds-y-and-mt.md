# One Genotype Store per ancestry holds Y and MT, each chromosome read from its own sample mask

## Status

Accepted. Issue [#538](https://github.com/opengwas/opengwasdb/issues/538), under epic #526.

- **Ruled by the owner, 1 December 2026** (#526, Decisions): a Genotype Store holds Y and MT in
  the same Store as the autosomes and X, one Store per ancestry. The masks (Y: males; MT: the
  samples with a chrM call; the autosomes and X: every sample) and the PCs staying autosomal are
  the owner's (ADR 0109, D5) and #538's.
- **Ruled by the orchestrator** at #538's review round 1: decisions 2, 3 and 6 accepted; the remit
  of `--ld-store-y` and `--ld-store-mt` (decision 7); and that a request is judged by its
  chromosome's own t_far (decision 8).
- **Ruled by the orchestrator** at #538b's review round 1: validation, not the reader, verifies
  masks and floors against their sources (decision 5).
- **Taken in implementation** (#538), open to review: the format's keys, where a Y or MT mask comes
  from (the conversion's Effective Keep), the sample axis's order, the refusals, the validation
  rule, and how clumping routes Y and MT rows to the one Store.
- **Ruled by the owner, 2 December 2026** (#538's narrow lane 538c): a restricted basis that is
  not of full rank refuses the build, no PC is dropped, and every full-axis basis is the plain QR
  it was (decision 4); resolving a request's chromosomes first applies only to a Store that reads
  a chromosome from a mask of fewer samples (decision 8).

What this ADR changes in other documents:

- [ADR 0109](0109-x-y-and-mt-in-ld-references.md) decisions 5 and 14 are **superseded for Genotype
  Stores**. A Genotype Store no longer needs a Store of Y alone or of MT alone: its Y and MT sit
  beside the autosomes and X. Decision 5 stands for LD Stores, which keep one sample axis, and
  `--ld-store-y` and `--ld-store-mt` stay for them, for Genotype Stores before 0.3.0, and for a
  0.3.0 Genotype Store of Y alone or MT alone beside an LD Store that does not hold that
  chromosome (decision 7). Its
  "Considered options" entry deferring "a per-chromosome sample axis" is taken here, for Genotype
  Stores. Decisions 6 (PCs stay autosomal, borrowed by Y and MT), 7 (`mac_min_haploid`) and 13 (Y
  and MT keep complete variants only) stand unchanged.
- `docs/spec/genotype-store.md`: format 0.3.0 and *Sample masks*; the `basis.npy` shape; the
  `genotypes.masks` rule.
- `docs/spec/store-format.md` §18.1: one Genotype Store holding Y and MT.
- `docs/store-format-compatibility.md`: the Genotype Store 0.3.0 row.
- `CONTEXT.md`: **Sample Mask**; **Y Store** and **MT Store** narrowed.

## Context

ADR 0109 decision 5 put Y and MT in Stores of their own because a store had one sample axis and
one n, and t_far depends on n:

- **Y** is males only, 0/2 hard calls; a female has no Y, and a 0 would be a default for data
  that does not exist (ADR 0109, *Considered options*).
- **MT** is the unrelated keep less the samples with no chrM call; in EUR 151 of 665 have none,
  and the conversion keeps 514.

That gave each ancestry three Genotype Stores where the owner wants one (#526). A Genotype Store
computes r on demand from its pgens: nothing in it is shaped by one n except the covariate basis,
the far and Partner Floors, and the pgen selection, so each can be made per chromosome.

## Decision

1. **Genotype Store format 0.3.0.** One sample axis, the ancestry's keep (n = `panel.n`), in the
   order of the first fileset holding every kept sample: its psam's own order, which that
   fileset reads unpermuted (a permutation there would move every mask onto other samples while
   every digest, a set's, agreed). Each fileset, and each chromosome it
   holds, is read from a **sample mask** of the axis: every kept sample for the autosomes and X;
   the Effective Keep of the Y or MT conversion for Y and MT. Provenance records `sample_masks`
   (each mask's positions on the axis, n, `samples_sha256` and its rows of `basis.npy`) and
   `chromosomes` (each chromosome's mask, n, `males`, `females`, `t_far`, `far_code_floor`,
   `partner_code_floor`), and each fileset its `mask`. The Store's own n, t_far and floors stay
   the whole axis's. 0.3.0 keeps 0.2.0's CPRA keys and ALT-signed r.

2. **A Y or MT mask is the conversion's Effective Keep** (*taken in implementation*). A fileset
   whose Conversion Record's `samples_sha256` is the keep file's is read for every kept sample,
   as before. One converted for fewer is read for its `<stem>.keep` (`haploid.convert` writes it
   beside the fileset), which must hash to that `samples_sha256` and hold only kept samples. So
   the Y mask is the males the Y rule kept (264 of EUR's 333), not every male: those are the
   samples its drops were counted over, and its complete-variant rule held. A Y or MT fileset
   converted for other samples and with no Effective Keep beside it is refused, naming it.
   `genotypes.masks` requires a recorded conversion (`variant_filters.ploidy.conversions`) for
   every fileset holding X, Y or MT, one of the whole axis included (a Store of Y or MT alone),
   holds that record to the fileset's own chromosome (a Y fileset's conversion relabelled MT, or
   an X drop record in its place, is refused), and holds each such fileset's mask digest to
   the record's `samples_sha256`. What a fileset holds is read from its pinned pvar's CHROM
   labels (`genotypes.pvar.fileset_chromosomes`, the reader the build's up-front check uses),
   never from the rows the filters left of it, so an MT fileset whose every variant was
   filtered out still needs its conversion (review 538c). A Store with no X, Y or MT left
   records no ploidy (ld-store §7), so a Genotype Store build reading an X, Y or MT fileset
   whose variants all fail the filters, with no other X, Y or MT kept, is refused: its record
   would reach no Store while the Store pinned the fileset. An LD Store pins no fileset, and
   builds such inputs as before #538 (review 538c round 2).

3. **Only Y and MT are read from a mask.** A fileset read for fewer samples than the axis holding
   any other chromosome is refused, judged by every chromosome its pvar names before a call is
   decoded, so one whose variants the filters would all drop is refused rather than left out. The
   same up-front read refuses a fileset holding Y, masked or read for the whole axis, whose
   samples are not all males by the psams' SEX. The autosomes, whose windows the PC Check scans,
   and X keep every sample. A fileset of every kept sample sets the axis, and a build with none is refused.
   Validation holds a built Store to the same rule, by the labels of each fileset's pinned pvar:
   a masked fileset naming any autosome or X is a `genotypes.masks` finding (review 538c
   round 2).

4. **Each mask has its own covariate basis.** The covariates are the Store's: the intercept and
   the PCs the PC Check chose on the autosomes (ADR 0109, D5), restricted to the mask's rows,
   with an orthonormal basis of their own. The whole axis's mask uses the Store's basis itself,
   so the autosomes and X are adjusted exactly as in a Store of one axis. A chromosome's n is its
   mask's count and its t_far is t_far(n, k), with both floors from it. `basis.npy` stacks one
   basis per mask, in `sample_masks`' order. A borrowed PC Check stays for a Store of Y or MT
   alone (ADR 0109, D6); the one Store runs its own check, on the autosomes.

   **A restricted basis that is not of full rank is refused** (*ruled by the owner*, 2 December
   2026, replacing review 538b's dropping rule). On a small mask a PC can be constant, or a
   combination of the intercept and the other PCs; QR would still return a unit column for it,
   a direction set by rounding, and regressing that out moves r. Dropping such a PC was tried and
   withdrawn: judged by its residual against its uncentred column, it took a full-rank PC varying
   by 1e-7 around its mean for constant (r .46358 became .82065), and it ran on the whole axis
   too, changing LD Stores. The rank is judged only for a mask of fewer samples than the axis,
   on the PCs centred and each scaled to unit length (`adjust.dependent_pcs`): a PC whose spread
   is within rounding of a constant, or one in a direction the scaled PCs' smallest singular
   values (at most 10⁻⁶ of the largest) leave unresolved, refuses the build, naming the
   fileset, its Effective Keep and the PCs. The PCs regressed out are then always the ones the
   PC Check chose (ADR 0109, D5). A full-axis basis is never judged: it is numpy's QR, bit for
   bit, as in every build before #538.

   **The tolerance, and what it does not decide** (*ruled by the orchestrator*, review round 1
   of #538c). `RESOLVED` is 10⁻⁶, √FLAT. It refuses a PC that is constant on the mask (its
   spread under `eps / RESOLVED` ≈ 2.2×10⁻¹⁰ of its size), and a PC that the intercept and the
   other PCs reproduce to within one part in 10⁶ (a smallest singular value of the centred,
   column-scaled PCs at most 10⁻⁶ of the largest): both leave QR a column whose direction
   rounding sets. It accepts everything else. A real PC whose relative spread on the mask is
   above about 10⁻⁶ is never refused unless the others reproduce it to that one part in 10⁶:
   centring rounds it by at most about 2×10⁻¹⁰ of its spread, far inside the tolerance. Below
   that scale constructed inputs can push the rule either way, and the two reviews of 538c did:
   one had refused a full-rank PC varying by 10⁻¹² around 0.25, and two PCs apart by an
   independent 10⁻⁸ direction; the other had accepted `PC2 = PC1 + 1`, PC1 spread by about
   5×10⁻¹⁰ in increments of 2⁻⁵⁰, whose centring rounding lifted the singular-value ratio to
   1.26×10⁻⁶. PCs computed from genotypes do not sit at that scale: EUR's ten, scaled as the
   rule scales them, have a smallest singular value 0.50 of the largest on Y's mask of 264 and
   0.25 on MT's of 514, and every one a relative spread above 0.9 (#538c fix round 1, the real
   EUR one Store at k = 10). So the rule is kept as it is, not tuned to those inputs. Its SVD is
   the reduced one, so no n × n matrix is formed; only with fewer samples than PCs, where U is
   at most k × k, is it the full one, whose directions past the singular values are null.

5. **A sample outside a chromosome's mask is never read as a genotype.** The pgen is read for the
   mask's samples alone, and no value stands in for the others. ogquery's reader refuses, at
   open, a fileset read for more or fewer samples than its mask holds, or for other samples (the
   SHA-256 of its psam's IIDs as it selects them) or for them in another order or at other
   positions than its mask's on the axis (the axis being the selection of a fileset of the whole
   axis), and, per request, rows whose fileset is read for another mask than their chromosome's. It keeps a chromosome's pairs at that chromosome's
   floors. Every mask index and count, a chromosome's males and females (or null) and its far
   and partner code floors, in reader and validation alike, is a whole number, and an index in
   range (ogquery's `mask_index` and `whole_number`): a reference of −1, an n of 264.5, females
   of `false` or a floor of 144.5 is refused, never read by Python's indexing or `int()`; so
   is a fileset's subset index outside its psam's samples or an order that is no permutation
   of its subset (ogquery's `fileset_indexes`, at open and in validation; review 538c round
   2). `genotypes.masks` validates the masks, the chromosomes' n, t_far and floors, Y's
   females (0), the axis's fileset against its psam's own order, the fileset selections against
   the axis (IIDs and order), and each chromosome's rows against its mask; and, against the
   sources, Y's mask against the psams' males and MT's against its calls (a sample with no
   chrM call has none). The build refuses the same Y mask before decoding, and the same MT mask
   as a missing call. Validation, not the reader, verifies masks and floors against their
   sources: the reader keeps its open checks of internal agreement, and every Store is
   validated before it is registered or read in production (*ruled by the orchestrator*,
   review round 1 of #538b).

6. **An LD Store keeps one sample axis.** An LD Store build refuses a fileset read for fewer
   samples than its keep, naming it and pointing to a Genotype Store or to a build of the
   fileset alone with its Effective Keep. Pan-UKB holds no Y or MT.

7. **Clumping reads Y and MT from the one Store** (*taken in implementation*). Given as an
   ancestry's `--ld-store`, a 0.3.0 Genotype Store holding Y or MT is also that ancestry's Y or MT
   Store: its Y and MT rows go to it at r2 = that chromosome's t_far, and `ld_stores_y` and
   `ld_stores_mt` record it with the chromosome's n, `samples_sha256`, t_far and r2 and the
   Store's other identity keys, so `clumps.structure`, `clumps.greedy` and `clumps.reclump` hold
   it as they hold a Y or MT Store. A Y mask recording a female, or unknown sexes, is refused.
   Re-clumping in `validate` needs only `--ld-store`.

   **The remit of `--ld-store-y` and `--ld-store-mt`** (*ruled by the orchestrator*, review round
   1 of #538). They give an ancestry a store of Y or MT alone beside an LD Store that does not hold
   that chromosome: an LD Store, a Genotype Store before 0.3.0, or a 0.3.0 Genotype Store of Y
   alone or MT alone, judged as ADR 0109 decision 5 judges a Y or MT Store. This is what EUR
   clumping needs: its LD Store is Pan-UKB's, with no Y or MT, so **EUR's Y and MT come as two
   standalone Stores beside the Pan-UKB primary**, a Genotype Store of HGDP+1kGP EUR's Y alone
   and one of its MT alone, each given with its flag. The one HGDP+1kGP EUR Genotype Store
   cannot stand in for them there: a flag refuses a Store that holds other chromosomes beside
   Y or MT (`clumps._judge_haploid`), so EUR's Y and MT Stores are still built on their own.
   *Superseded 9 Dec 2026 (owner, stores#601):* those standalone Stores were never built, and
   the owner's ruling of 7 Dec routes EUR's Y and MT to the one HGDP+1kGP EUR Genotype Store
   (OGL-00001). A flag now accepts a 0.3.0 Genotype Store holding the chromosome under its own
   mask beside others, read through that mask as `held_haploid` reads an ancestry's own Store.
   Its r codes at 511 against Pan-UKB's 2047, so a Y or MT Store's rows are coded at their
   ancestry's LD Store's `r_scale`, rounded away from zero (a member's coded r² never falls
   under the r2 it was clumped at), where ADR 0109 decision 5 refused another scale.
   Where the ancestry's LD Store already holds the chromosome under
   its own mask, the flag naming another path is refused (the rows would have two stores and the
   choice would go unrecorded), and naming the same path is accepted as that Store, so a splice
   that re-gives each recorded store replays unchanged.

8. **A request is judged, and its Bound published, by its chromosome's own t_far**
   (*ruled by the orchestrator*, review round 1). ogquery's `proxies` and `clump` judge a request
   on a masked chromosome against that chromosome's t_far as well as the Store's
   (`Reader.t_far_of`), refusing what a Store of it alone would refuse
   (`threshold_below_t_far`, naming the chromosome and its t_far). `Proxies.t_far` and
   `LDMatrix.t_far` publish the largest t_far of their chromosomes, and a matrix over
   chromosomes of different t_far labels each cell's Bound by its own chromosome's
   (`LDMatrixByChromosome.t_far_by_chromosome`). A request names a chromosome whether or not
   its variants are present: an Absent key is judged by the chromosome it names (where the
   Store holds it), and an empty region publishes its chromosome's t_far. In a Store that reads
   a chromosome from a mask of fewer samples, the chromosomes are resolved before any threshold
   is judged, so at any r² the refusal names the chromosome: at r² 0.02 an Absent Y key is
   refused at Y's 0.0792, not the Store's 0.0314. Every other store, every LD Store and every
   Genotype Store before 0.3.0 or of one mask, is judged in its old order, before any key is
   looked up (`requests.window_before_lookup`), so missing Partner Rows and a threshold refusal
   are never preempted by a key the lookup refuses (ld-store §9; owner, 2 December 2026). On EUR, Y's t_far is
   0.0792 and the Store's 0.0314: a Y proxies request at r² 0.05 is refused, its key present or
   Absent, as the Y Store refuses it.

## Considered options

- **Females on Y read as 0, or a mask applied at query time over a full-width read.** A default
  for data that does not exist, and the full-width read would decode the very calls the mask
  exists to exclude. Rejected; the pgen selection is the mask.
- **One basis over the whole axis for every chromosome.** Y's and MT's projections would be onto
  covariates over samples they do not hold: wrong r. Rejected.
- **Every male as Y's mask, from the psam's SEX.** The Y rule drops males missing more than 2% of
  the remaining sites (ADR 0109, D13); their calls are incomplete, and a build refuses a missing
  call. The Effective Keep is the mask the rule made.
- **A per-chromosome t_far in LD Stores too.** LD Stores hold no Y or MT (Pan-UKB has neither),
  and their format would move for nothing. Not done.

## Consequences

- `opengwasdb ld build --genotypes` given the main pgens and the converted Y and MT filesets,
  with the unrelated keep, writes one Store. The Stores recipe (opengwasdb-stores, the follow-on
  lane of #538) moves from `--store main|Y|MT` to one build per ancestry. The R2 rebuild of EUR,
  and the AFR, AMR, EAS and SAS builds, are each approved with their cost.
- On the Test Panel fixture LD on Y and MT from the one Store equals LD from the separate Stores
  code for code, and the autosomes' equals the main Store's
  (`tests/ld/test_genotype_one_store.py`). A Hybrid with PAR1, non-PAR X, Y and MT hits clumps
  the same against the one Store as against the separate Stores
  (`tests/ld/test_clump_one_store.py`).
- Genotype Stores of 0.1.0 and 0.2.0 read, validate and clump as before, each chromosome from the
  one axis. A package before this one refuses a 0.3.0 Genotype Store.
- `LDStore.t_far` stays the Store's own (the whole axis's), which clumping uses for the
  autosomes and X; `LDStore.t_far_of(chrom)` is a masked chromosome's.
- A male heterozygous non-PAR X call is ruled on in ADR 0109 D3 (the owner's clarification of
  1 December 2026, #548): the conversion drops the site and records it, and the Store carries
  the record as X's `variant_filters.ploidy.conversions` entry. This ADR adds no rule to it;
  `genotypes.masks` holds that record to the X fileset as it holds a Y or MT conversion.
