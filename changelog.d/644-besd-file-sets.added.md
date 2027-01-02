- **`build-ragged-besd --file-sets` builds one Ragged Store from several BESD file sets
  (issue #644, ADR 0130).** The first argument is then a table of `besd_prefix`, `tissue`
  and, optionally, `indel_references`. Each set keeps its own allele frequencies, checked
  once a set; the Store's axis is the union of theirs; an Analysis id two sets hold is
  refused; and the manifest names every set with its files' checksums.
  `build-ragged-besd` also takes `--id-separator` (default `::`), for a registry that refuses
  a colon in an Analysis id, and `--n-workers` (default: every usable CPU); a build of
  one file set is faster in less memory, with the same stored values.
