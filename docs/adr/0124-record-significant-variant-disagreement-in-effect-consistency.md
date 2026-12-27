# Record significant-variant disagreement in effect consistency

## Status

**Accepted** by the owner, Gibran Hemani (`explodecomputer`), on 27 December 2026. They asked
for the significant-variant test in the engine and the mark for SEs derived from P in
[opengwasdb-stores#643](https://github.com/opengwas/opengwasdb-stores/issues/643), and accepted
the behaviour below as built: a warning and a record rather than a refusal, and a flag at 5 or
more variants and more than 5%. The fraction's representation is an implementation decision.
Extends [ADR 0069](0069-refuse-an-effect-that-contradicts-its-sources-p-value.md).

## Context

ADR 0069 compares medians. A source whose SE was rounded to one figure can therefore pass
while thousands of its apparent Top Hits disagree with the file's P. GCST90244669 has 4,610
variants past 5e-8 by beta/SE and 596 by its P. The hash sample of 20,000 rows cannot count
these few variants exactly.

A disagreement is not itself proof of a defect. Firth and saddlepoint P-values, genomic
control on P, and BOLT-LMM's non-infinitesimal P can differ from a valid Wald beta/SE. A
person must read the paper rather than have the build choose between the statistics.

## Decision

On every row the existing scan offers with a finite beta/SE and source P in `(0, 1]`, count
rows past 5e-8 by each measure. A row **disagrees far** when it passes 5e-8 by one measure
and fails 5e-7 by the other. Exclude rows whose SE was derived from P and skip a declared
`joint_2df` Analysis.

Each side disagrees in its hits when at least 5 far rows are strictly more than 5% of that
side's 5e-8 hits. Count the sides separately. The flag is their union; it never changes the
existing `passed`, `skipped` or `refused` outcome and never refuses a build. The build logs
a warning naming the Analysis, and validation reports `effect_consistency.hits_disagreement`
as a warning.

The Resolution Record and `analyses.tsv` carry the two hit counts, the two far counts, the
flag, and the number of scanned usable rows. These are exact counts accumulated in
`ConsistencySample.admit`, not counts from the medians' hash sample. A build's first
1,000,000 rows, or a resolver scan that stops early, describes only that scan. No second
source read is made to turn a partial scan into a whole-file one.

`se_from_p_value` is the fraction of scanned usable rows whose SE was derived from P. Blank
means not measured, never zero. On those rows Z and P are the source's own, but SEs of null
variants have about 10% median error, which matters for a Mendelian randomisation outcome.

The columns are additive, so `format_version` does not move. `EFFECT_CONSISTENCY_RULES`
becomes `effect_consistency/2`. A splice takes the union of these optional columns, leaving
unmeasured rows blank; both answer proofs treat an absent column as blank while comparing
every recorded value. Cached checkpoint evidence records the rule version. A resume of a
checkpoint written before these columns existed keeps its recorded verdict (outcome, reason,
medians) and leaves all seven columns blank: it does not scan the study files again, because
a file replaced since would give evidence about rows the Store does not hold. Blank means not
measured, never 0 or `false`; validation accepts it, neither warning nor recording a pass. Format 0.4.0 Increment pins do not include `build_rules`; the older ALID pin
retains ADR 0112's equality rule.

## Real-source check

All 16 published `round_se` and 3 published `se_from_p` sources, plus 30 sources whose
calibration counts had no far disagreements, were read through `check_effect_consistency`
with 16 workers. The 1,000,000-row scans flagged 6 of the 19 targeted sources and none of
the 30 controls. Whole-file scans flagged 7 targeted sources and no controls, the same 7
Analyses flagged by applying this rule to `hits-z-vs-p.tsv`'s calibration counts.
GCST90704630 and GCST90704632 gained the flag at full depth, while GCST90103634 lost its
prefix flag. Thus 12 of the 19 known-faulty sources are unflagged even over the whole file:
GCST90295950, for example, has 589 far disagreements among 24,185 beta/SE hits but does not
meet the cutoffs. An unflagged Analysis can still be wrong, at either scan depth. Outputs
and logs are in
the orchestration run's `tmp/E2/prefix.json`, `whole.json`, `real-prefix.log` and
`real-whole.log`.

## Consequences

- Rounded-SE sources that passed the median checks become visible without being rejected.
- Readers can distinguish false-Top-Hit candidates (beta/SE only) from missed-hit candidates
  (P only), and can see how much of a source was read.
- A flagged release remains valid, but validation does not present it as an unqualified pass.
- Older tables keep the new columns absent on rewrite. Tables with the original five outcome
  columns remain valid. A splice unions the optional columns without inventing measurements.
- The flag is a review prompt, not a clean-bill-of-health test: an unflagged Analysis can
  still carry a known effect or SE defect.

- Rule equality (ADR 0112) stays for format 0.3.x. An Increment built under
  `effect_consistency/2` is refused by a SOURCE built under `effect_consistency/1`, so a
  0.3.x Hybrid needs the engine it was built with to take Increments. 0.4.0 Hybrids are
  not affected.

## Rejected

- **Refuse on disagreement.** Rejected because the named statistical methods can produce
  this pattern with valid effects and SEs.
- **Count the hash sample.** Rejected because a few dozen variants can be invisible in it.
- **Read the rest of a source after a bounded scan.** Rejected as a second read and because
  the recorded scan size makes the limit explicit.
- **Turn the flag into a fourth `effect_consistency` outcome.** Rejected to keep existing
  readers' three-outcome contract unchanged.
