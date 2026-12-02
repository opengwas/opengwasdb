- **A 0.4.0 build keeps a GWAS Catalog row its harmoniser placed nowhere where dbSNP
  confirms its position (issue #542).** In an older harmonised GWAS Catalog file, a row
  whose `hm_code` is 14, 15 or 16 was dropped as `hm_unplaced` by every build (#410),
  because its main-column position might be GRCh37 or on a scaffold. Most of them are
  right. A 0.4.0 `build-hybrid` or `build-dense-vcf` (one given `--byte-genome` and
  `--dbsnp`) now reads such a row at that position and, once every other row is routed,
  forms its CPRA and keeps it where dbSNP names that CPRA and the row's own rsid, if it
  has one, is dbSNP's for it: the same rsid, one merged into it, or one its dispute
  lists. An rsid cell that names no rs identifier (`RS16`, a bare `16`) drops the row.
  Each row is judged on its own rsid, never another Analysis's, and such a row never
  changes another row's route, admission or value, nor whether the build succeeds: it
  takes no part in a lift, a lift collision or the both-assembly drop; it is dropped
  where an ordinary declaration of its Routing Key routes elsewhere or is dropped, where
  a version-2 Variant Reference freezes its key otherwise, and where an ordinary row of
  its own Analysis is placed at its CPRA. A source declared on another assembly drops
  its own such rows. Every other such row is still dropped as `hm_unplaced`. The
  Admission record counts kept rows per Analysis as `hm_unplaced_verified`, which is
  part of rule set `admission/18`. A record part written before this change has no such
  count, and a summary is refused from it; a Hybrid checkpoint of format 10 is refused at
  resume (checkpoint format 11): start the build again. `validate`'s
  `manifest.lift_reference_changed` finding on an `admission/17` release now says that
  release also dropped every such row. A Ragged build, and any 0.3.0 build, still drops
  them all. OGS-00032 has two Analyses in this layout. Genome-wide, 9,327 of their 9,385
  such rows now check out, and each was checked against dbSNP independently; 78 of those
  then fall below an Analysis's MAF floor. On chr21–22 the build keeps 226 of 228.
  Across six Analyses no other row is admitted, dropped or signed differently. An
  Analysis that gains rows re-fits its stored-SE encoding, so its other SEs move within
  the codec's rounding.
