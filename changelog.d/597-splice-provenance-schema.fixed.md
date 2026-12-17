`splice-release` holds every input's per-Analysis provenance to one schema check, in
`--plan` and again as it writes, before anything is staged (#597): an indexed record whose
counts are not one non-negative integer per Analysis of its own input (a short Increment
list was joined into fewer counts than Analyses), an `analysis_index` anywhere, nested
records included (it was left stale after a drop), positional counts under `completion`,
a known keyed list that is not keyed by `analysis_id`, a `sample_size_repair` record that is
not what `repair-sample-sizes` writes, and any repair record in an Increment, are refused
by input, manifest and path, a drop-only plan included. The repair record's `flagged` ids
are now filtered to the kept Analyses with its lines; they were carried whole, naming
replaced and dropped Analyses.
