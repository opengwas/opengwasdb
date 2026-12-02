- **A lifted site whose source rsid dbSNP places 100,000 bp or more away, or only on
  another chromosome, is dropped as `lift_rsid_disagrees` (#543, the owner's ruling of
  2 Dec 2026).** The chain and dbSNP's own remapping sometimes disagree, and then the
  lifted statistics may sit at the wrong locus. The nearest place dbSNP gives the rsid
  decides: its own CPRAs, those a dispute lists it at, and its current rsid's where it
  was merged away. An rsid dbSNP does not hold, no rsid, an rsid placed at the site's
  own position with other alleles, anything nearer, and every row of a GRCh38 source are
  kept. Dense VCF and Hybrid builds ask once per lifted site, with the first rsid its
  sources name it by; Ragged GWAS-SSF and BESD builds ask per row (per `.esi` SNP ID).
  `DbsnpRsids.placements` and `.nearest_placements` give an rsid's places in the table.
- **`admission/18` gains the reason `lift_rsid_disagrees`, appended last.** `validate`
  refuses an `admission/18` release whose `provenance.admission.dropped` lacks it
  (`manifest.cpra_admission`), and an `admission/17` one carrying it; a Hybrid's
  membership read refuses the first too. A Hybrid checkpoint of format 11 is refused at
  resume (format 12).
