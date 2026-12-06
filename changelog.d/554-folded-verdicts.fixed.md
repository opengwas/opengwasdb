- **A declared row whose own spelling forms no CPRA no longer refuses a build when
  another source spells its Routing Key in another case (issue #554).** A Routing
  Key's verdict combined only its placed spellings, so a declared row whose own
  spelling formed no CPRA (a harmonised GWAS-SSF row naming GRCh38's ALT as its REF)
  found the entry of an undeclared, lower-case spelling another Analysis placed, with
  no verdict of its own there, and the build stopped in Pass 2 ("no source was read
  under this row's declaration"). It stopped the staged OGS-00011 0.4.0 build after
  27 hours. Every sighting that placed nothing under its declaration now adds that
  declaration's drop to its key's entry, so the row is dropped under its own reason
  (`ref_mismatch` here), as it is when no other spelling was placed: what an Analysis
  keeps no longer depends on the Analyses it is built with. No placed route changes.
  One case is refused instead: two hg19 sources whose case-variant spellings of one key
  lift to one CPRA, one dropped as `lift_rsid_disagrees` by its own rsid and the other
  admitted under the same declaration ("conflicting verdicts after case folding"); before
  this, the dropped spelling's rows were placed through the other's entry, in silence.
