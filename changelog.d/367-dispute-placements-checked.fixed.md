- **Where dbSNP places an rsid, a dispute counts only where the table names its CPRA
  by the chosen rsid (#367, #543, ADR 0110 §1).** A table whose `disputes.tsv.gz`
  listed a CPRA the index did not hold, or held under another rsid, was refused when
  that CPRA was looked up but still placed the listed rsids there, so a lifted row
  could be dropped as `lift_rsid_disagrees` against a CPRA the table lacks. Asking
  where an rsid is placed now looks every disputed CPRA up first and refuses such a
  table. On `cpra-rsids-v4b` all 103,843 disputes pass, and the check costs 0.3 s
  once per opened table.
