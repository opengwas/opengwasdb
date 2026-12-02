- **A dispute counts only where the table names its CPRA by the chosen rsid (#367,
  #542, #543, ADR 0110 §1).** A table whose `disputes.tsv.gz` listed a CPRA the index
  did not hold, or held under another rsid, was refused when that CPRA was looked up.
  It still placed the listed rsids there, and still listed them for that CPRA. So a
  lifted row could be dropped as `lift_rsid_disagrees` against a CPRA the table lacks.
  Asking where an rsid is placed, or what a dispute lists, now looks every disputed
  CPRA up first and refuses such a table. On `cpra-rsids-v4b` all 103,843 disputes
  pass, and the check costs about 0.4 s once per opened table.
