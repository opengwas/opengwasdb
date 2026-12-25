# Genotype Store sidecar

Status: implementation of opengwas/ogld#91; authority: opengwas/ogld#18's owner rulings of 20–21 November
2026 and opengwas/ogld#91's relative-path ruling. ADR 0100 records the storage choices.

Where the code lives (opengwas/ogquery#11, 27 November 2026): the read side of what this
specifies -- the reader, the pgen reading, `Block` and `r`, and the layout a read opens, with the
open-time refusals below -- is ogquery's, `ogquery.ld.genotypes`, behind ogquery's `genotype`
extra, and `opengwasdb.ld.open` is `ogquery.ld.open`. opengwasdb writes and validates the sidecar.
The contract below is unchanged. A Genotype Store is read from a local path only.

## Container and shared data

A local Zarr v3 root has `genotype_store` provenance, format `0.3.0` (a build's: keyed by CPRA,
r signed for ALT, its `sign` array all +1, with `cpra_normal_form`, as an LD Store of 0.3.0;
#462, ADR 0111; and each chromosome read from its own sample mask, §Sample masks; #538,
ADR 0113), `0.2.0` (the same, one sample axis for every chromosome; still read) or `0.1.0`
(sorted, one axis; still read), and no `ld_store` attribute. Opening it as an LD Store is refused; opening an LD Store
as a Genotype Store is refused. `ogquery.ld.open` (`opengwasdb.ld.open`) dispatches by the root key.

`variants/`, its chromosome ranges, ALID Index and companion are exactly
ld-store.md §2/§14, written by the same writer and assembly and read by
VariantTable. No Near Band, Far Pairs or Partner Rows are materialised.

## Adjustment data

`genotypes/` is a Zarr group containing local uncompressed NumPy files. Each
`.npy` descriptor records its shape and SHA-256 under provenance `arrays`.
Readers use `np.load(mmap_mode="r", allow_pickle=False)` and refuse missing,
unreadable or differently shaped/typed arrays. V is the Variant Set size,
n the kept sample count and k the covariate count.

| file | dtype | shape |
|---|---|---|
| `pgen_row.npy` | little-endian int64 | V |
| `fileset.npy` | little-endian int32 | V |
| `projection.npy` | little-endian float64 | V × (k + 1) |
| `norm.npy`, `sign.npy` | little-endian float64 | V |
| `basis.npy` | little-endian float64 | (Σ mask n) × (k + 1); n × (k + 1) before 0.3.0 |

Calls are not stored or cached. `adjust.prepare` writes the projection, norm
and sign; `adjust.r` alone computes correlation. Sign is +1 for A1=ALT, −1
otherwise. Sample selections and optional reorder arrays are persisted for
each fileset, together with its original sample count and panel name.

## Sample masks (format 0.3.0)

One Genotype Store per ancestry holds the autosomes, X (with its PARs), Y and MT (#538,
ADR 0113). Its **sample axis** is the keep file's samples, n = `panel.n`, in the order of the
first fileset that holds them all: that fileset's psam order, which it reads unpermuted and in
ascending order. Each fileset, and every chromosome it holds, is read from a
**sample mask** of that axis:

| chromosome | mask |
|---|---|
| autosomes, X | every kept sample |
| Y | the males its conversion kept: its Effective Keep (`<stem>.keep`) |
| MT | the kept samples its conversion kept: the keep less those with no chrM call |

A Y or MT fileset whose Conversion Record's `samples_sha256` is not the keep file's is read for
its Effective Keep, which must sit beside it, hash to that `samples_sha256` and hold only kept
samples; without it the build is refused, naming it. Only Y and MT are read from fewer samples
than the axis holds: a fileset read for fewer whose pvar names any other chromosome is refused
by those chromosomes before a call is decoded, so one whose variants the filters would all drop
is refused all the same. A Y fileset's mask must hold males alone by the psams' SEX, refused
before a call is decoded; an MT fileset's, samples with a chrM call, refused as a missing call
(build-inputs §7). A fileset of every kept sample must set the axis, and an LD Store build
refuses any mask but the whole axis (an LD Store keeps one sample axis and one n).

A chromosome is computed over its mask alone. Its covariates are the intercept and the Store's
PCs (chosen by the PC Check on the autosomes; ADR 0109, D5) restricted to the mask's rows, with
an orthonormal basis of their own; the whole-axis mask's is the Store's, numpy's QR of the
intercept and the PCs, as in a Store of one axis. A restricted basis must be of full rank over
the mask's samples, judged on the PCs centred and each scaled to unit length: a PC whose spread
is within rounding of a constant, or that lies in a direction the scaled PCs' smallest singular
values (at most 10⁻⁶ of the largest) leave unresolved, refuses the build, naming the fileset,
its Effective Keep and the PCs. No PC is dropped (ADR 0113, decision 4). Its n is the mask's count, and its t_far = t_far(n, k),
k being the Store's, with the far and Partner Floors from it. A sample outside a
chromosome's mask is never read as a genotype: its pgen is read for the mask's samples, and no
value stands in for the others.

Provenance records, beside the Store's own n, t_far and floors (the whole axis's):

- `sample_masks`, a list, one per distinct mask, in the order a fileset first reads it: `n`,
  `samples` (the mask's positions on the axis, ascending), `samples_sha256` (as
  `panel.samples_sha256` hashes a keep), `basis_rows` ([start, stop) of `basis.npy`, which
  stacks each mask's basis in this order);
- `chromosomes`, by name, each chromosome the variant table holds: `mask` (its index in
  `sample_masks`), `n`, `males` and `females` of the mask by its psams' SEX (both null when any
  of its samples' sex is unknown, and only then), `t_far`, `far_code_floor` and
  `partner_code_floor`;
- in each `filesets` entry, `mask`: the index of the mask it is read for.

A reader reads a chromosome's r from its mask's samples and keeps its pairs at that chromosome's
floors. It refuses at open a fileset read for more or fewer samples than its mask holds, or for
other samples (their SHA-256), naming the fileset and the mask; and a request whose rows lie in
a fileset of another mask than their chromosome's. A store before 0.3.0 has one mask, the whole
axis, for every chromosome.

## Provenance and input paths

Provenance records source hashes, panel n, assembly, filters, dropped counts,
PC File hash/source, complete PC Check, k/covariate names, encoding, near/far
distances, t_far and both code floors, t_partner, software and build cost.
`counts` records only `cpras_left_out` (`alids_left_out` at 0.1.0); it does not claim stored
pair counts.
`pc_diagnostic` is null because the sidecar computes no exhaustive pair pass.

`filesets` contains pgen/psam/pvar pins plus sample selection. Each pin contains
`path`, `size`, `mtime_ns` and `sha256`. Paths are written using
`os.path.relpath(input, sidecar_root)`, POSIX separators, with `..` allowed.
They resolve against the opened sidecar root, not the working directory.
Every resolved fileset member must exist and match its recorded size on open. A
refusal names the file and changed field. There is no path-override API.
`mtime_ns` is recorded and not compared: a copy or a download changes it and not the
content (ADR 0100, clarified). An open does not hash the files either, so whoever copies
or downloads a Genotype Store's files checks their SHA-256 against these pins then; a
file replaced by another of its recorded size is otherwise not noticed.
`inputs` additionally pins the keep file and, at k > 0, PC File. Validation
checks all input hashes and every adjustment array hash.

## Validation and publication

The shared variant/chromosome/ALID and applicable provenance rules judge the
canonical shared data. `genotypes.provenance` checks the genotype envelope,
`genotypes.inputs` checks every external pin including SHA-256, and
`genotypes.arrays` checks all array descriptors/hashes, dimensions against n/k/V,
finite projections, positive finite norms, A1 signs, each mask's basis orthonormal and
nonnegative row/in-range fileset mappings. From 0.3.0, `genotypes.masks` checks the sample
masks: every mask index, count and position, and each chromosome's males and females (or null)
and code floors, is a whole number, and every index in range; each fileset's subset indexes
are whole numbers below its psam's `samples`, ascending and distinct, and its order a
permutation of the subset's positions, judged before any is used (ogquery's
`fileset_indexes`, which the reader's open asks too); each
mask's samples are distinct ascending positions of the axis, n of them, its basis rows follow
the previous mask's, and one mask is the whole axis
(`panel.samples_sha256`); every fileset holding X, Y or MT by its pinned pvar's CHROM labels
(not by the rows the filters kept), one of the whole axis too, has a recorded conversion of
that chromosome, a whole `Conversion` (Y, MT) or `XDrops` (X) with exactly its keys
(`ld.format.conversion_typed`, the check `provenance.ploidy` makes too), and its mask digest is that conversion's `samples_sha256` (its Effective
Keep), and a masked fileset with none is refused; each chromosome's `males` and `females` are
its mask's samples' counts by the psams' SEX, both null exactly when one of them has no known
sex; the
store records exactly its variant table's chromosomes, each with its mask's n, t_far = t_far(n,
k) and both floors from it; only Y and MT are read from fewer samples (a fileset read for
fewer whose pinned pvar names an autosome or X is refused, filtered out or not), Y from no
female; the
fileset that sets the axis reads its psam in its own order; each fileset's psam IIDs, as it
selects and orders them, are the axis's at its mask's positions; every row of a chromosome is
in a fileset of that chromosome's mask; and, against the sources rather than the record, Y's
mask holds only samples the psams give as male (SEX 1) and MT's only samples with a call at
every MT row the store holds. Validation, not the reader, holds masks and floors to their
sources (ADR 0113, decision 5). A missing prerequisite is a finding,
not a passed rule. Input/array content is immutable during reading; hashes are
integrity pins, not producer authentication.

The builder runs these same checks before writing `genotype_store`. A failed
candidate remains unreadable. Once the claim is written, the shared companion
assembly validates correspondence and publishes its optional pointer atomically
as in ADR 0098. Its failure can leave a complete sidecar without a companion,
never a half-published mapping. `opengwasdb ld validate` and `opengwasdb.ld.validate`
dispatch by kind; the LD Store validator's rules and behaviour are unchanged.

## Pair answers

`matrix` computes in bounded row blocks using one BLAS thread, quantises only
through REncoding, and applies ld-store.md §8 unchanged. Pairs on different
chromosomes or beyond far_bp are NaN; beyond near_bp, codes below the recorded
far floor are NaN (the Bound). Diagonal entries are 1. Fills and Absent remain
the existing query module's responsibilities. `region` uses the same vectorised
assembly and existing region refusal. Regions compute only the upper triangle,
in 128-row arithmetic tiles and 16-row quantisation stripes, then mirror the
codes. This follows the LD Store's earlier-variant orientation and avoids both
recomputing correlations and a square-sized temporary allocation.

## Threshold queries and clump working set

`partner_row(s)` computes only within far_bp and keeps codes at the recorded
Partner Floor within near_bp and far floor beyond it. Existing proxies/clump
modules retain all threshold, edge, ordering and refusal semantics of
ld-store.md §9, including threshold_below_t_partner despite the lack of physical
Partner Rows.

The explicit reader seam `clump_rows(chrom, local_hit_rows, window)` is a
context manager yielding a lead-row callable. An LD Store returns its existing
partner_row with no reads or precomputation. A Genotype Store decodes only that
component's hits once as request-local working memory, computes each surviving
lead against hits within the window through `adjust.r`, and releases the block
when the component ends. It never sets reader attributes to restrict a request,
never computes an eliminated lead's row, and retains no calls between queries.

Large pgen reads decode disjoint 8,192-row output slices on at most four native
reader threads, each leasing its pgen handle. Handles are kept for the reader's lifetime, one
thread at a time, at most eight idle, and released by `close()`. `Genotypes.rows_into` writes into
the final float64 buffer; only physically reordered rows are permuted in place
when possible. No hard-call substitution is made for dosage-bearing inputs.
The builder checks completeness, so query reads rely on the pinned, immutable-input
contract instead of scanning every dosage.

BLAS is bounded to one thread while requests are active. A process-wide active
count and a single control thread keep threadpoolctl's controlling-thread
ownership consistent: the last request restores the caller's original limit.
No decoded calls or array mappings are held by this control mechanism. Reader
processes use spawn, not inherited readers or executors after fork.
