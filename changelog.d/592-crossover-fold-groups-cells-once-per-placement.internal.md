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
