- **Reference Completion's LD-block fits run without scikit-learn's per-alpha checks
  (#599).** Profiled on a real OGS-00011 block (chr22, 11,401 rows, 3,317 Analyses),
  `ElasticNetCV` validated its Gram matrix again at each of its 100 alphas on every
  fold: 1.7 million `check_array` calls in one block. The completion now runs the same
  fit with scikit-learn's own path functions (`completion.elastic_net`), checks skipped,
  and Analyses observed at the same rows of a block share their folds and Gram
  matrices. Every fill is bit-for-bit the same (all 331 sampled fits of the block, and
  the tests' designs with and without weights and Gram matrices). CPU per fit fell from
  155 ms to 104 ms; the coordinate descent itself is 59-61 ms of either.
- **A completion's block checkpoints key each fill by its block row (#599).** A fill
  held its 64-byte ALID: 77 bytes a fill, about 605 GB of checkpoints written and read
  back for OGS-00011, and a binary search of the axis's ALIDs per fill to merge them. A
  fill is now 17 bytes, naming its row of the block's keys, which the checkpoint holds
  once and the merge resolves once a block. The CPRA block checkpoint format moves to
  10 and the 0.3 one to 5; an older checkpoint is refused, naming its format, and the
  completion starts again.
