# Quality checks for GWAS summary statistics

*28 December 2026, updated 30 December 2026*

GWAS summary files can be well formed and still be wrong. Of the 3,317 analyses published in [OGS-00011](https://github.com/opengwas/opengwasdb-stores), OpenGWASDB's European Store of GWAS Catalog studies, 398 (12%) needed a correction or had to be removed, and all of them had passed the checks in place when the Store was built.

This report describes the checks that found them. Each one asks a question the file can answer about itself, or that a second study or a reference panel can answer for it.

Three lessons shaped the set:

- **No single check is enough.** A study with every effect reversed passes every test that looks only inside its own file.
- **Labels can't be trusted.** Column names, trait descriptions and units were each wrong in some files, so the numbers have to confirm them.
- **A flag is a reason to read the paper, not a verdict.** Several statistics that look wrong are legitimate choices by the authors.

## The checks at a glance

| Check | What a sound study shows | What it catches | What it can't see | How it runs |
| --- | --- | --- | --- | --- |
| Frequency against a reference | Positive correlation | Frequency reported for the other allele | Whether the effect belongs to that allele | Automatic |
| Signs of linked variants | Almost no pairs disagree | Effects on the wrong allele in part of the file | A study reversed throughout | Script, by hand |
| A/T and C/G variants where genome builds change strand | Under 5% fit the other allele | Effect and frequency on the wrong allele after a lift between builds | Frequencies near 0.5, and borrowed frequencies | Automatic |
| Share of minor alleles with a positive effect | About 0.5 | A statistic with no sign | Which direction is right | Script, by hand |
| Correlation with other studies of the trait | Positive | A study reversed throughout, duplicates, swapped files | Traits nobody else has studied | Judgement |
| Implied trait SD | The value its scale predicts | Wrong effect scale | A scale that happens to give a similar SD | Automatic |
| SE against allele frequency | Slope of -1 on log scales | Effects per SD of genotype | Faults that scale every SE equally | Automatic |
| SE under each genetic model | Constant under the additive model | Recessive, dominant and dominance effects | Interaction effects | Script, by hand |
| Rounding step of the SE | Small next to the SE | SEs with too few figures | Rounded effects | Automatic |
| Effect against P, typical variant | Median difference near 0 | Odds ratios read as betas, wrong SE column | Faults only at strong variants | Automatic |
| Effect against P, Top Hits | The same variants pass | False or missing Top Hits | Faults with few hits, or under 5% of them | Automatic |
| Fit to a small reference panel | No better than chance | Frequencies borrowed from HapMap or 1000 Genomes | Frequencies from a large panel | Script, by hand |
| Share of variants with &#124;z&#124; below 1 | About 0.68 | Files holding only significant variants | Light filtering | Script, by hand |
| Matching z-scores and checksums | No close match | The same data under two labels | Overlap between genuinely different studies | Script, by hand |

## Effect allele and direction

No one test proves that effects belong to the stated allele, so we use five that cover each other's gaps.

### Signs of linked variants

Two variants in strong linkage disequilibrium must have z-scores whose signs agree with the sign of their correlation. We compare pairs with &#124;r&#124; above 0.8 in a panel of the study's ancestry, where both variants have &#124;z&#124; above 1.5. Variants with a frequency within 0.05 of 0.5 are left out.

Pairs are counted separately by whether the two stated alleles fall on the same side of a frequency of 0.5. The pattern names the fault:

| Same side of 0.5 | Opposite sides | Fault |
| --- | --- | --- |
| Agree | Agree | None, or every effect is reversed |
| Agree | Almost all disagree | Effects are for the minor allele |
| Agree | Unrelated | Cohorts were probably combined on different alleles |
| About half disagree | About half disagree | Signs are unrelated to the stated alleles |

In a lung function study (GCST90244092), 20,395 of 41,195 linked pairs disagreed. Its z-scores had kept their sign where harmonisation swapped the alleles. After reversing those rows, 21 pairs disagreed.

### A/T and C/G variants where genome builds change strand

Some stretches of the genome are read on opposite strands in GRCh37 and GRCh38. Lifting a variant across one must complement its alleles. For most variants a missed complement shows, because the alleles no longer match the reference. An A/T or C/G variant keeps the same two letters, so nothing looks wrong, but its effect and frequency now belong to the other allele.

The GWAS Catalog's harmonised files have this fault where the Catalog lifted a GRCh37 study. Its lift keeps the new position and [discards the strand](https://github.com/EBISPOT/gwas-sumstats-harmoniser/blob/9151eef7e99cba7b30393ba98a2b0781979e3876/bin/liftover.py). It then chooses one strand for every A/T and C/G variant in the file. OpenGWASDB's own lift complements the alleles.

**How we detect it.** Take the A/T and C/G variants inside stretches the [UCSC chain file](https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/) maps to the reverse strand. Keep those whose panel frequency is at least 0.15 from 0.5, and count how many of the study's frequencies fit the other allele better.

| Store | Studies tested | Under 5% reversed | 5% to 50% | Over 50% |
| --- | --- | --- | --- | --- |
| OGS-00011, European | 3,243 | 638 | 113 | 2,492 |
| OGS-00032, East Asian | 322 | 35 | 0 | 287 |
| OGS-00033, African | 181 | 60 | 6 | 115 |

These are the studies with their own frequencies and at least 20 such variants. Six Stores that the engine lifted itself, or whose files were already on GRCh38, had none reversed.

**When the frequencies are borrowed.** A panel's frequency is right for its allele whatever the effect says, so this check always passes. Use the signs of linked variants instead: pair each A/T or C/G variant with a nearby variant of another kind. That found 471 more studies in OGS-00011. As a test of the method, it was run on 2,059 studies already flagged by their frequencies, and it agreed on 2,015.

**How to correct it.** Reverse the effect, and the frequency too if it is the study's own. Judge each variant, not each study: some variants in these stretches are right in nearly every file, and in 79 studies between 10% and 50% are reversed. The reader now does this from the variants nearby and the study's own frequencies as it reads a file ([ADR 0127](./adr/0127-a-harmonised-file-is-read-on-the-forward-strand.md)), and `validate` runs the frequency check. The published Stores have not been corrected yet ([issue 367](https://github.com/opengwas/opengwasdb/issues/367)).

### Share of minor alleles with a positive effect

About half of minor alleles should raise any trait. Across the published and planned studies, the middle 98% had a share between 0.47 and 0.56.

Seven brain connectivity studies (GCST90809456 to 462) had a share of 1.00. Their statistic carries no sign, so they say nothing about direction. They had passed the linked-variant test.

### Agreement with an independent study

This is the only test that sees a study reversed throughout. We correlate z-scores with other studies of the same trait, at about 243,000 HapMap3 variants.

- **Body composition from MRI (14 studies):** r = -0.92 with published subcutaneous fat.
- **FEV1/FVC (2 studies):** r = -0.65 to -0.83 with four other studies.
- **Child bone density (GCST004772):** r = -0.85 with a second study.

Well-understood variants settle doubtful cases. In the liver fat file from the MRI set, the *PNPLA3* and *TM6SF2* alleles known to raise liver fat appeared to lower it. Lead variants in FinnGen did the same job for frozen shoulder and hearing impairment.

A negative correlation isn't always a fault. Reaction time and household income bands are scored in opposite directions by different studies, so a person has to judge each one.

### Traps in harmonised files

Harmonised GWAS Catalog files carry a code saying what was done to each row. Codes 6, 8, 11 and 13 mean the alleles were swapped. On those rows:

- a beta is reversed and the frequency is changed, but a z-score is left as it was;
- a value in the odds ratio column is inverted, even when the column really holds betas.

Older files keep the study's original alleles in the main columns and put the harmonised ones in columns starting `hm_`. Codes 12 and 13 mean the original alleles are on the reverse strand, and code 9 means the strand of an A/T or C/G variant couldn't be settled. Until 30 December 2026 OpenGWASDB read the main columns without using these codes, which had two effects on the published Stores:

- **Lost variants.** Rows with codes 12 and 13 don't match the reference and are dropped: a median of 5,821 rows (all rows dropped for that reason) in each of 728 studies in OGS-00011. Four studies lost over 40% of their rows.
- **Wrong direction.** Rows with code 9 are kept. In GCST003043, GCST003044, GCST003045 and GCST003900, about half of the A/T and C/G variants tested on chromosomes 20 to 22 are reversed.

## Effect scale

The standard errors reveal the scale of the effects, whatever the file's labels say. This was the most common fault by far.

### Implied trait SD

For a per-allele effect, the standard error depends on the trait's SD, the allele frequency p and the sample size N. Rearranged, the file gives an estimate of the SD:

```text
s = median( SE × √( 2p(1−p)N ) )
```

We take the median over up to 50,000 variants with a minor allele frequency of at least 5%. With k as the proportion of cases, each scale predicts a different value:

| Scale of the effects | Implied SD | With 5% cases |
| --- | --- | --- |
| Log odds, logistic model | 1/√(k(1-k)), never below 2 | 4.59 |
| Linear model on a 0/1 outcome | √(k(1-k)), never above 0.5 | 0.22 |
| Standardised trait | 1 | 1 |
| Raw units | The trait's own SD | Not applicable |

The screen accepts log odds when the measured value is 0.8 to 1.7 times the prediction. Imputation loss and uneven case fractions across cohorts both raise it. A linear model on 0/1 is recognised within 10%.

Without case counts, the implied SD can rule log odds out but can't prove them. Body mass index in kg/m² has an implied SD of 4.7, which would also fit a disease with 5% cases.

### Effects per SD of genotype

A per-allele SE shrinks as a variant gets more common: on log scales, SE against √(2p(1-p)) has a slope of -1. If effects are per standard deviation of *genotype*, every SE is about the same and the slope is near 0.

The screen holds a study when the slope is above -0.2. No single factor can correct these: each variant needs its own.

### Recessive and other non-additive effects

The Store reads every effect as the change per copy of the allele. A recessive study instead compares people with two copies against everyone else. Its numbers look ordinary, and the GWAS Catalog may not say which model was used.

The SE shows the model, because it depends on how much the tested genotype varies. With p as the frequency of the effect allele, SE × √V should be the same at every frequency when V is the variance for the model used:

| Model | V |
| --- | --- |
| Additive | 2p(1-p) |
| Recessive | p²(1-p²) |
| Dominant | (1-p)²(1-(1-p)²) |
| Dominance deviation | (2p(1-p))² |

**How we detect it.** Take variants with a minor allele frequency of at least 10% and group them into bands of *effect* allele frequency, each 0.05 wide. Find the median of SE × √V in each band, then divide the largest by the smallest. A study is non-additive when that ratio is below 1.1 for a non-additive model and above 1.3 for the additive one.

| Studies | Additive | Best non-additive model |
| --- | --- | --- |
| Typical study | 1.01 | About 1.5 |
| Six leptin studies (GCST90007316 to 318, 328 to 330) | 3.3 | 1.06 (recessive) |
| GCST006801 and GCST006802 | 1.5 | 1.01 (dominance deviation) |

These eight were the only ones among the 4,259 published and planned studies the test could judge. The leptin paper ran both additive and recessive models, and its additive results pass.

**Why the slope isn't enough.** The slope in the previous section can miss these studies. It was about -2.5 for the leptin studies, but in a simulation where the effect allele was the common one at half the variants, a recessive study gave -0.5, which the screen accepts. A steep slope isn't proof either: 118 published studies are below -1.3, and only these eight are non-additive.

**What we do.** These studies are removed. The average per-copy effect of a recessive allele is p times its recessive effect, so no single factor converts a study. Swapping the alleles doesn't just change the sign either: a recessive effect of one allele is a dominant effect of the other. The P-values are still valid tests of their own model, so the studies could return once the Store can label them ([issue 679](https://github.com/opengwas/opengwasdb-stores/issues/679)).

### Values that aren't effects at all

- **Odds ratios in the beta column.** The typical value sits near 1 instead of near 0. In GCST002047, all 2.3 million variants looked genome-wide significant, against 61 by P.
- **Z-scores in the beta column.** The SE is exactly 1 on every row, and the "effect" matches P exactly. We found this in 24 East Asian studies.
- **Betas in the odds ratio column.** Some values are negative, which no odds ratio can be.
- **A joint or interaction test.** The effect is one coefficient, and P tests two together. These can't be converted to a variant effect.

### Converting to a common scale

| Found | Correction | Exact? |
| --- | --- | --- |
| Log odds divided by an SD | Multiply by that SD | Yes |
| Linear on 0/1 | Multiply by 1/(k(1-k)) | Approximate: good for small effects, too large for strong ones |
| Per SD of genotype | Divide by √(2p(1-p)), variant by variant | As good as the frequencies |
| Z-score | z/√(2p(1-p)(N+z²)) | An estimate, in SD units |

The linear conversion was tested in UK Biobank. *TCF7L2* gave an odds ratio of 1.38 for diabetes, against 1.37 published. *ABCG2* gave 2.54 for gout, against 1.74.

## Rounding and precision

A standard error printed to one or two figures creates false Top Hits, because the Store calculates z as beta divided by SE. In GCST90244669, 4,610 variants passed 5e-8 by beta and SE, against 596 by the file's own P.

**How we detect it.** The screen finds the smallest gap between the distinct SEs in a file. If that step is 10% of the typical SE or more, z can be 5% off, and the study is held.

**How we fix it.** Keep the published beta and recover the SE from P:

```text
SE = abs(beta) / z(P)
```

At significant variants this was within 1% (median) in the study we tested. Deriving the SE from allele frequency instead was 24% off, because sample size varied between variants.

The method has limits:

- **P must come from the same test as beta.** Four glycaemic trait studies took P from a separate analysis of the normalised trait, so we kept their own SEs.
- **P reported as 0 gives no SE.** Those rows keep the published SE, or the strongest hits would vanish.
- **Variants with no effect get noisy SEs,** with a median error of about 10%. That matters when a study is the outcome in Mendelian randomisation, so the Store records the fraction of SEs that came from P.
- **Rounded betas can't be recovered.** When a beta is only a few units in its last figure, an SE derived from it is unreliable too.

## Agreement between effects and P-values

Most files report an effect, an SE and a P-value, so each can be checked against the others. We do this twice, because a fault can hide at either end.

### Across the whole file

For a sample of 20,000 variants, we compare the P implied by beta and SE with the P in the file, on the log10 scale. The study is refused if the median difference is more than 1, a factor of ten.

The median is deliberate. A few variants tested another way shouldn't fail a study, but a wrong scale or column moves every row. Sound studies had medians of 0.35 or less.

### At the Top Hits

The median can't see a fault that only shows at strong variants, so we also compare the significant ones over the whole file. A variant *disagrees far* when it passes 5e-8 by one measure and fails 5e-7 by the other.

A study is flagged when at least five variants, and more than 5% of the hits on that side, disagree far. Hits by beta and SE and hits by P are counted separately: one suggests false hits, the other missing ones.

Across 3,218 comparable studies in OGS-00011, 98.6% of hits by beta and SE also pass by P.

### Legitimate reasons to disagree

This check warns and never refuses, because good studies can fail it:

- P from a Firth or saddlepoint test, beside an ordinary beta and SE;
- genomic control applied to P but not to the SE;
- mixed models that report a P from a different model than the effect.

Passing isn't proof either. Of 19 studies with known SE faults, the 5% rule flagged only 7.

## Allele frequency

Whose frequencies a file holds matters as much as whether they look right, because several other checks rely on them.

### Reported for the other allele

We correlate a study's frequencies with a reference over up to 20,000 variants. A negative correlation means they belong to the other allele. Only the sign counts: a genuine study reached just +0.88, while a flipped one sits near -1.

The result is "unverified", never "passed", when fewer than 500 variants overlap. A reference that holds minor allele frequencies is refused, because it would make a flipped study look sound.

### Borrowed from a reference panel

Some consortium files give HapMap or 1000 Genomes frequencies in place of their own. A small panel gives itself away: with 120 chromosomes, every frequency is a whole number divided by 120. In the sex-specific GIANT files, 100% of frequencies fit that pattern, against 19% expected by chance.

At least 36 legacy files were like this.

### Missing

662 GWAS Catalog studies had been left out of OGS-00011 only because they report no frequencies. Where the variant is on the linkage disequilibrium panel, we use the panel's frequency and record that it isn't the study's.

### A placeholder

One planned legacy study, `ieu-a-1008` (platelet count), gives a frequency of 0.5 for every variant. Its implied SD came out at 101. With frequencies from the panel it is 76, so its effects would have been about 25% too small. The scale screen passed it, because a slope can't be calculated when the frequency never changes. A constant frequency should be treated as missing.

### What you lose without the study's own frequencies

| Check | Borrowed or filled frequencies |
| --- | --- |
| Frequency for the right allele | Always passes, so it means nothing |
| Genetic ancestry | Returns the panel's ancestry, whatever the sample was |
| Implied trait SD | Still works, less precisely |
| Linked-variant signs | Unaffected: this becomes the main check on direction |

### Rare variants

False hits gather at low frequencies, so raising the frequency floor is sometimes the right repair. In a fasting insulin study, false hits fell from 1,069 at a 0.5% floor to 251 at 1% and 108 at 2.5%.

## Sample size, case counts and completeness

### Case counts

The conversion from a 0/1 scale depends directly on the case counts, so a wrong count gives a wrong effect. Using 8,554 cases for heart attack in UK Biobank, where the Store holds 10,693, would have made every effect 24% too large.

- A count that contradicts one already held is refused.
- Where the scale is known, the implied SD tests the counts. In 20 menstruation studies the scale was right, but the counts covered only one of two stages.
- Counts estimated from the SEs are labelled as estimates.

### How the trait was coded

Two UK Biobank tea traits had "6 or more cups" coded as the number 600. The implied SD of about 21 exposed it. Each trait mostly compares some 80 heavy drinkers with 65,000 other people, and its hits can't be relied on.

### Files holding only significant variants

With no signal, 68% of variants have &#124;z&#124; below 1. Nine published studies had almost none, because their files had been cut to significant variants. The Store had then filled in the rest of the genome from the hits alone. Such studies are to be removed, and new ones are not admitted.

### The same data under two names

We compare z-scores between all pairs of studies, and file checksums. A correlation above 0.9 is worth a look. This found:

- a "visceral fat" file that holds subcutaneous fat;
- one BMI file published as both men and women;
- two COVID-19 studies holding the same data.

Comparing with a both-sexes study showed that the BMI file is the women's.

### Studies that end up empty

A frequency filter drops every variant that has no frequency. One legacy study lost all 5.2 million rows this way, and a query would have read it as "no association". Building a genome-wide Store now fails if any study would be empty.

## When a check fails

The paper decides, not the number. A correction needs the statistical model, the units and the case fraction each confirmed by the paper or by the file itself. If one can't be confirmed, the study is left out, or left as it is and named in the release notes.

| Fault | What we do | What it needs first |
| --- | --- | --- |
| Wrong scale, one factor for the whole study | Rescale beta and SE inside the Store | Confirmed model and counts |
| Per SD of genotype, Z-scores or misfiled effects | Convert a copy of the file, then rebuild | The guard for that fault passes on the whole file |
| Rounded SE | Recover the SE from P in a copy, then rebuild | P from the same test as beta |
| Effects reversed, in whole or in part | Reverse them in a copy, then rebuild | Linked variants agree afterwards, and an independent study or a known variant confirms direction |
| A/T and C/G variants reversed where builds change strand | Reverse those variants, then complete the affected regions again | Agreement with panel frequencies or linked variants, variant by variant |
| No sign, joint test, non-additive model, cohorts misaligned, only significant variants | Remove | Nothing: the file can't be corrected |

Three habits kept the repairs safe:

- **The original is never changed.** Each repair writes a copy, with a record of the fault, the reason and both checksums.
- **Each repair has a guard.** It refuses a file that doesn't show the fault, so a correction can't be applied to a sound study.
- **The same checks run again afterwards.** Reversed files were accepted only once linked variants agreed.

## Checking a new study

The order matters: later checks assume the earlier ones passed.

1. **Columns and completeness.** Alleles, effect, SE and P are present. The share of &#124;z&#124; below 1 is near 0.68. The checksum and z-scores match no other study.
2. **Frequencies.** Check that they vary. Find out whose they are: the study's, a small panel's, or none. If they are the study's own, correlate them with a reference.
3. **Effect against P.** Compare across the file, then at the Top Hits.
4. **Precision.** Check the SE's rounding step.
5. **Scale.** Check that the SE falls with allele frequency as the additive model predicts, then compare the implied SD with what the stated scale predicts.
6. **Direction within the study.** Check linked variants, then the share of minor alleles with a positive effect. If the file was lifted from another build, check A/T and C/G variants where the strand changes.
7. **Direction against others.** Correlate with independent studies of the trait, or look up variants of known effect.
8. **Read the paper** for anything flagged, and record the decision with its evidence.

Steps 3 to 5 run in the registry's scale screen and in the engine, except the genetic model comparison in step 5. So does the frequency correlation in step 2. The genetic model comparison, the linked-variant test, the strand-change check, the minor-allele share, the &#124;z&#124; share and the comparison with other studies are still scripts run by hand. Building them into the release workflow is [issue 654](https://github.com/opengwas/opengwasdb-stores/issues/654).

The minor-allele share and the &#124;z&#124; share need no judgement, so they could refuse a study automatically. Comparison with other studies will always need a person.

## What the checks found

In OGS-00011, 398 of 3,317 published studies have a fault that is now decided: 216 will be rescaled in place, 101 rebuilt and 81 removed. The changes go out with the Store's next release.

The six recessive leptin studies were found after this count. They bring the removals to 87, and aren't in the figures or the chart here.

![Bar chart of 398 studies by the fault that decided what happens to them. Wrong effect scale 271, not a variant effect 47, effect direction 32, SE and P-value disagree 31, only significant variants 9, wrong data under the label 8.](assets/gwas-quality-checks-faults.svg)

Each study is counted once, under the fault that decided what happens to it. The 271 with a wrong scale break down as:

- 135 log odds or log hazards that had been divided by a trait SD;
- 83 linear models on a 0/1 outcome, labelled as log odds;
- 47 effects per SD of genotype;
- 4 on a scale based on effective sample size, at half the size of log odds;
- 2 whose units the paper doesn't settle.

### Other Stores

- **UK Biobank (OGS-00009):** 2,258 of 2,514 studies weren't in the SD units their files claimed. Of these, 1,846 were linear models on 0/1. All but 15 were corrected in the release of 27 December 2026.
- **East Asian studies (OGS-00032):** 24 held Z-scores as effects.
- **Million Veteran Program:** the Top Hits of 369 studies disagree with P. The cause isn't yet known ([issue 651](https://github.com/opengwas/opengwasdb-stores/issues/651)).

### Legacy and new studies

The same checks ran on 1,012 studies considered for the next OGS-00011 release, 401 of them legacy `ieu-a` and `ieu-b` studies. Of these, 970 go in, some after a repair. The most common repairs were reversing effects and converting from a 0/1 scale.

Faults that belong to the source files are being compiled for the GWAS Catalog: 3,843 files so far, 3,424 of them with A/T and C/G variants reversed where the builds change strand ([issue 652](https://github.com/opengwas/opengwasdb-stores/issues/652)).

## Limits and open questions

- **Lone studies can't be checked for a full reversal.** 439 planned studies correlate with nothing published at 0.15 or more. If the paper reports a lead variant, comparing it by hand is the only test left.
- **Small or sparse studies give weak answers.** Two of the legacy studies excluded for direction had only 28 and 42 usable linked pairs. Below some number the result should read "not tested". That number isn't set.
- **The genetic model test needs correct frequencies for the effect allele,** and a sample size that doesn't change much with frequency. 28 studies couldn't be judged by it.
- **The implied SD can't separate every scale.** A trait in raw units can match a log odds prediction by chance.
- **Conversion from a 0/1 scale is approximate,** and worst for strong effects and rare outcomes.
- **Direction tests need a panel of the right ancestry.** They have been run with European and East Asian panels only.
- **The thresholds were set on these studies.** They separate sound from faulty here, and should be tested on a new collection before they refuse anything automatically.

## Sources

The rules and thresholds come from the code and decision records:

- Scale, rounding and Top Hits: [`effect_scale_screen.py`](https://github.com/opengwas/opengwasdb-stores/blob/main/src/manifest_generation/effect_scale_screen.py) and [issue 643](https://github.com/opengwas/opengwasdb-stores/issues/643)
- Repairs: [ADR 0046](https://github.com/opengwas/opengwasdb-stores/blob/main/docs/adr/0046-shared-hybrids-take-analyses-from-several-source-collections.md), section 9
- Effect against P: [ADR 0069](adr/0069-refuse-an-effect-that-contradicts-its-sources-p-value.md) and [ADR 0124](adr/0124-record-significant-variant-disagreement-in-effect-consistency.md)
- Whose frequencies: [ADR 0123](adr/0123-a-store-says-whose-allele-frequencies-an-analysis-holds.md) and [issue 640](https://github.com/opengwas/opengwasdb-stores/issues/640)
- Genetic model: [issue 679](https://github.com/opengwas/opengwasdb-stores/issues/679)
- Direction tests: [issue 654](https://github.com/opengwas/opengwasdb-stores/issues/654)
