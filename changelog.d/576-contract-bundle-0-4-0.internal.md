- **A Store Reader contract bundle at format 0.4.0 (issue #576).**
  `tests/store_reader_contract/0.4.0/` holds six small format 0.4.0 Store Releases --
  Dense, Ragged and Hybrid, each Observed-Only and Reference-Completed -- and what each
  answers to every question `ogquery.digests` asks, beside the 0.3.0 bundle. Each release
  is what the builders write from one set of inputs (`tests/cpra_contract_world.py`), with
  nothing planted after the build: CPRAs either side of the sidecar's 24-byte key and over
  100 bytes, rsids absent, multi-allelic, disputed and merged, `source_cpra` in states 0, 1
  and 2, an interior Rho Matrix, an Overflow-only Analysis and an Indexed Variant Subset.
  Every release spans chromosomes 1, 2 and X, so each poses every range question. The
  contract test also asks every 0.4.0 release a merged rsid, the three `VariantMiss`
  reasons and a `NotNormalCpra` refusal, which `ogquery.digests` does not ask yet. One run
  of `generate.py` writes both bundles, and `pixi run -e dev contract-check` compares both.
  The 0.3.0 bundle moves to bundle 6: its four Hybrid releases record the admission rule
  set the builder now applies (`admission/18`, #540), which they had not been regenerated
  for, and nothing else in it changes.
