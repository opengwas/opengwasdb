- **An `n` plane no longer decides how `se` is coded (#586, ADR 0117, lifting ADR 0067
  §4).** `ogdb validate` no longer refuses an `n` plane beside an `int8_residual` `se`,
  and the Store Reader (ogquery) reads such a release, where it refused it as unreadable.
  The SEs are the same values whether or not their rows' N is kept, and the residual
  codec's gates still bound its error. `build-ragged-besd --sample-size-table` is
  unchanged: it still keeps `se` in `float16` beside its plane, by its own choice.
