- **A lifted site whose source rsid dbSNP places 100,000 bp or more away, or only on
  another chromosome, is dropped as `lift_rsid_disagrees` (#543, the owner's ruling of
  2 Dec 2026).** The chain and dbSNP's own remapping sometimes disagree, and then the
  lifted statistics may sit at the wrong locus. The nearest place dbSNP gives the rsid
  decides: its own CPRAs, those a dispute lists it at, and its current rsid's where it
  was merged away. An rsid dbSNP does not hold, no rsid, an rsid placed at the site's
  own position with other alleles, anything nearer, and every row of a GRCh38 source are
  kept, as is an rsid above the table's range or one spelt with non-ASCII digits or
  more than 20 of them. Dense
  VCF and Hybrid builds ask once per lifted site, with the rsid of the first-ranked hg19
  source that names it; Ragged GWAS-SSF and BESD builds ask per row (per `.esi` SNP ID).
  Two BESD rows that form one CPRA still both drop as `off_axis`, whatever their rsids.
  `DbsnpRsids.placements` and `.nearest_placements` give an rsid's places in the table.
- **`admission/18` gains the reason `lift_rsid_disagrees`, appended last.** `validate`
  refuses an `admission/18` release whose `provenance.admission.dropped` lacks it
  (`manifest.cpra_admission`), and an `admission/17` one carrying it; a Hybrid's
  membership read refuses both, and names the Analysis whose counts carry a reason its
  rule set lacks. An increment refuses, before
  ingest, a SOURCE whose `admission/18` declaration lacks it. A Hybrid checkpoint of
  format 11 is refused at resume (format 12).
