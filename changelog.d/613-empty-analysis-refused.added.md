- **A Dense or Hybrid build refuses an Analysis that would be stored with no associations** (#613). It
  names each one, how many rows its source had, and why they were dropped, before any array is written.
  Until now such a study entered the Store empty, and every query read it as "no association":
  5,223,057 rows with no allele frequency did, under a MAF threshold. `validate` has a new rule,
  `associations.every_analysis`, that fails a genome-wide Dense or Hybrid Store holding one, so a splice
  refuses it too. A build also logs a warning for each Analysis that loses more than 10% of its rows for
  having no allele frequency. Ragged Stores are not affected.
