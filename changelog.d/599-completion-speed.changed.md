- **Reference Completion's LD-block fits run without scikit-learn's per-alpha checks
  (#599).** Profiled on a real OGS-00011 block (chr22, 11,401 rows, 3,317 Analyses),
  `ElasticNetCV` validated its Gram matrix again at each of its 100 alphas on every
  fold: 1.7 million `check_array` calls in one block. The completion now runs the same
  fit with scikit-learn's own path functions (`completion.elastic_net`), checks skipped,
  and Analyses observed at the same rows of a block share their folds and Gram
  matrices. Every fill is bit-for-bit the same (all 331 sampled fits of the block, and
  the tests' designs with and without weights and Gram matrices). CPU per fit fell from
  155 ms to 104 ms; the coordinate descent itself is 59-61 ms of either.
