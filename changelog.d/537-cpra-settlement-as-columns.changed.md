- **A 0.4.0 build settles its sites and writes its CPRA axis as columns, not one
  Python object a site (#537).** Nothing it writes changes: on OGS-00009's three
  whole-genome Analyses (`ukb-b-10001`, `ukb-b-10753`, `ukb-b-17409`, dbSNP 157), every
  file of the Store Release and its Admission Record is byte-identical to the previous
  version's, the manifest's `created_at` aside, at 0.4.0 and at 0.3.0. Settlement keeps
  its owners: ogquery's `to_cpra_snvs` for SNVs and the scalar `to_cpra` for every other
  site, now also the test oracle. #543's rsid check is still one bulk call, now asked
  by placement (contig, then position), near dbSNP's key order. `write_variant_axis`
  also takes an axis's rows as `AxisRows`, which holds only their keys and reads each
  row's columns from its key, so no row's columns can contradict it;
  `build-dense-vcf` and `build-hybrid` build it from their CPRAs as held. Over two runs
  each (5 workers), that build took 656 s against 848 s, and 610 s at 0.3.0: its
  extra time over 0.3.0 fell from 238 s to 46 s. Its parent process's peak anonymous
  memory fell from 12.8–13.2 GiB to 9.6 GiB (about 1,420 to 1,050 bytes a site).
