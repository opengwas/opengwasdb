- **`opengwasdb ld convert-legacy --donor-rows-only` keeps only the donor's rows (#532).** The
  owner ruled on 2 Dec 2026 that Pan-UKB EUR's 519 source-only rows are dropped. Their pairs
  needed about 11,876 more source parts (about 1.33 TB). With the option, a row that only the
  source holds is excluded, and neither its diagonal nor its pairs are read. The choice is
  recorded:
  - in the plan's identity, so an admit-all plan is not reused;
  - per chromosome, as `source_only_excluded` (the count and the SHA-256 of the CPRAs);
  - in `source.description.donor_rows_only` (the ruling, the count and the digest);
  - in `variants_dropped.source_only_excluded`.

  Without the option a conversion is unchanged (ld-store §7).
