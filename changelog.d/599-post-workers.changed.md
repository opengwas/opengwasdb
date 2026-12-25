- **`build-dense-rho` and `build-indexed-subset` run on every usable CPU unless told
  (#599).** Both are a published release's post steps, and both ran in one process:
  `build-dense-rho`'s `--n-workers` defaulted to 1, which neither the re-splice's
  `run.sh` nor the stores planner overrode (2,763 s on OGS-00011), and
  `build-indexed-subset` had no workers at all (hm3 on OGS-00011: 5,331 s, one process
  at an 87 GiB peak, most of it in the kernel faulting in the EAF exception table's
  2.02 G entries and the arrays made from them).
  - Both take the completions' and the splice's default: every CPU the process may run
    on, each pool capped by a quarter of available memory. `--n-workers` still sets it.
  - `build-dense-rho`'s per-pair MLE pool is now capped by memory too, as its banded
    read of the grid already was.
  - `build-dense-rho` thins the variant axis from the position sidecar's columns (a
    Hybrid's Dense Component from the shared axis's, at its rows), not from a Python
    record a row: on OGS-00011, 1 s and 1 GiB instead of 300 s and 12 GiB, keeping the
    same rows.
  - `build-indexed-subset --n-workers` is new. Each worker copies whole output files of
    the planes, a tile of Analyses that is whole inner chunks of the primary plane, so
    each primary chunk is read once (62-Analysis tiles over OGS-00011's 64-wide chunks
    read hm3's twice). Each worker also re-keys a window of a side table, sorts it and
    spills it. The parent merges the runs a bounded range of keys at a time into the
    table's compressed shard, holding at most one window's entries, whatever the
    subset's size. `--band-cells` now bounds a unit at one output shard by one inner
    chunk where that is more than the budget.
  - `splice-release` passes its `--n-workers` to the Rho Matrix's added pairs, to each
    Indexed Variant Subset's rebuild and to the proof's Rho, which had run on one
    worker: the Hamilton splice spent 1,868 s in Rho and 3,652 s in hm3 at 32 workers.
    The builders' worker count has no library default now, so no caller gets one
    worker by leaving it out.
  - The Rho MLE pool counts the parent's batches, results and joined estimates in its
    budget. The batches are views of the pairs, not copies.
  - What the build writes is unchanged, array for array and attribute for attribute
    (bar the build's time and version).
