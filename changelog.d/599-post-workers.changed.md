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
    the planes, and re-keys the side tables a window of entries at a time; the parent
    sorts the kept entries once. No process holds a whole side table.
  - What the build writes is unchanged, array for array and attribute for attribute
    (bar the build's time and version).
