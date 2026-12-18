- **The Hybrid crossover fold partitions its cells by shard once per placement
  and rewrites each touched shard once and whole in every plane, `se_exact` and
  the narrow `n` grid included (issue #592).** `write_shard_cells` scanned every
  crossover coordinate once per touched shard and plane. The fold now sorts the
  cells into shard groups once per placement and hands that partition to z, SE,
  EAF, the imputed mask or `r2_pred`, and an Increment's `se_exact` where they
  share a shape and shard (`store.shard_groups`). The partition works from its
  own read-only int64 copy of the coordinates, so a caller changing its arrays
  afterwards moves no value. `partition_peak_bytes` states its working memory
  from the cells and the shards they touch, never the plane's shape; at 100,000
  cells the traced peak stays inside it for int32, uint32 and int64 coordinates.
  The writer releases each shard's band before reading the next. The `n` grid's
  cells, column-mapped, are partitioned on their own. A crossover N whose
  Analysis has no grid column, or whose Dense Component has no grid at all, is
  refused by name before any plane is written; with no grid and no N, the fold
  writes none. `se_exact` and the `n` grid were written through
  `set_coordinate_selection`, a read-modify-write the whole-shard guard refused;
  they are now whole-shard writes. No answer, count, quality record or
  `format_version` changes.
