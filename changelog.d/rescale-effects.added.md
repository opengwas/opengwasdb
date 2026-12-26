- **`opengwasdb rescale-effects` puts a wrongly scaled Analysis on its true Stored Effect Scale
  without rebuilding it (opengwasdb-stores#643, ADR 0122).** It multiplies the Analysis's stored
  SE, wherever the release holds it, by one factor, and corrects its scale columns; beta is
  `z * se`, so it follows, and Z, P, EAF and N do not change. A reviewed table says why each scale
  is wrong, and the factor is computed from the release's own metadata. The result is a new
  release, swapped in as `repair-sample-sizes`' is, and `splice-release` carries its record.
