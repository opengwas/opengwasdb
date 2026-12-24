- **The columnar readers read identity columns and `hm_code` as text under every pandas
  (opengwasdb#579).** The GWAS-SSF, FinnGen and metrics-projection blocks read the
  chromosome, both alleles and the harmoniser code as pandas' `category` dtype. From
  pandas 3.1 (pandas GH#56044) `read_csv` infers a category's type, and `opengwasdb`
  declares `pandas>=2.0`, so a fresh `pip install` resolves 3.1.2. A harmonised GWAS-SSF
  source's `hm_code` then arrived as ints, and `build-hybrid` refused it with
  `AttributeError: 'int' object has no attribute 'strip'`. A chromosome column that held
  only numbers merged `01`, ` 1` and `1.0` into the float `1.0`, and the FinnGen and
  metrics-projection blocks wrote ALIDs such as `1.0:100:A:G` and `23.0:500:A:G` with no
  error. Each column is now read as text and made a category afterwards, so its
  categories are the cells the source spells, whatever pandas runs. The output is byte
  for byte what 0.40.0 gives under pandas 3.0.6. A category that is not text now raises
  `TypeError` at the seam that judges it, so it is never judged.
