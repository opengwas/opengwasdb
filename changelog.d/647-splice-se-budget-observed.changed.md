- **`splice-release` holds an added Analysis's exact SE exceptions to the 2%
  budget on its observed SEs alone (opengwasdb-stores#647, ADR 0112).** It counted
  imputed ones too, which no build has and no completion refuses, so it refused 129
  of OGS-00009's 1,126 new Analyses over poorly predicted imputed variants. Those
  SEs are held exactly and recorded, and the 1% error budget still covers every
  cell. The splice report and `se_fit` gain the observed counts.
