- **`splice-release` keeps the kept Analyses' Top-Hit standard errors bit for bit
  (opengwasdb-stores#647).** `rescale-effects` rounds a tier's SE apart from its plane's in the
  last bit, so a splice of a rescaled release, which rebuilds the tiers from the planes, failed
  its own proof: OGS-00009's did, after every other check had passed. Each kept row
  that is still the source's hit now takes the source's SE.
