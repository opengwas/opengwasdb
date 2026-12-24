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
- **The signed-z guard and the LD-matrix read parse numbers as Python does under every
  pandas (opengwasdb#579).** Both used `read_csv`'s default float parser, which is off by
  up to thousands of ULP before pandas 3.1 and exact from 3.1, so their answers turned on
  the pandas installed. Under 3.0.6 a z column whose only negative value was
  `-0.0000000000000000001` read as `-0.0` and was refused as unsigned, and a matrix-only LD
  block whose correlation was `0.79999999999999989` kept two components where 3.1.2 kept
  one. The guard now reads with `float_precision="round_trip"`, as the readers do. The
  matrix read, a fallback for a block whose eigendecomposition is missing or unreadable,
  reads a well-formed matrix with `np.loadtxt` before pandas 3.1, which is exact and faster
  than either `read_csv` parser there (1.9 s against 2.4 s for 0.40.0's read of a real
  3,525-square block), and anything else with `read_csv`'s `"round_trip"`, as before; from
  3.1 `read_csv` reads it all. On a real 9.5-million-row z column and two real UKB LD
  blocks, nothing changes under 3.0.6.
- **`pandas>=2.2.2` (was `>=2.0`).** 2.2.2 is the first pandas built against NumPy 2;
  2.1.1 with NumPy 2.4 fails at `import pandas` (`numpy.dtype size changed`).
