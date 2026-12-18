- **The Hybrid crossover fold partitions its cells by shard once per placement
  and rewrites each touched shard once and whole in every plane, `se_exact` and
  the narrow `n` grid included (issue #592).** `write_shard_cells` scanned every
  crossover coordinate once per touched shard and plane; the fold now sorts the
  cells into shard groups once (`store.shard_groups`, at most 29 bytes a cell and
  8 a touched shard, whatever the plane's shape) and hands that partition to z,
  SE, EAF, the imputed mask or `r2_pred`, and an Increment's `se_exact` where
  they share a shape and shard. The `n` grid's cells, column-mapped, are
  partitioned on their own. `se_exact` and the `n` grid were written through
  `set_coordinate_selection`, a read-modify-write the whole-shard guard refused;
  they are now whole-shard writes. No answer, count, quality record or
  `format_version` changes.
  Measured at 3118273f on the #591 protocol, worlds built afresh: every frozen
  reference is reproduced, each crossover repetition partitions once per
  placement and writes each fold array no more often than the baseline (6 per
  array on `sparse`, 1 on `dense`), with shard-write bytes, peak RSS and scratch
  unchanged. The `n` grid's write rose from 0.05 to 0.25 s on `sparse`; the
  one-worker slowdowns `compare` lists are in phases this change does not run
  (`benchmarks/README.md`). The benchmark world now stamps its extracted variant
  reference with the frozen gzip mtimes, so a fresh world is the frozen one byte
  for byte.
