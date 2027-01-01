- **`resolve-analyses` no longer fails every Analysis of a lifted BESD file set over one
  multi-base substitution.** An `.esi` row such as `TTT`/`CTT` raised
  `LiftoverProjectionError` as the file set was read, so no Analysis reading it resolved.
  Such a row is now left out of the lifted annotations, as an indel already was. The build
  is unchanged: it places these rows itself.
