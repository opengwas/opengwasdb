`splice-release` holds every input's per-Analysis provenance to one schema check, by one
traversal, in `--plan` and again as it writes, before anything is staged, a drop-only plan
included (#597). Each record is held to its writer: `se_out_of_range` and
`crossover_overwritten` must hold exactly their writer's counts for the release's format,
one non-negative integer per Analysis of their own input (a short Increment list was joined
into fewer counts than Analyses; a part missing on both sides was carried); a known keyed
list must be a list of records naming distinct Analyses of its own input (a mapping was
silently rebuilt, an Increment row for a kept Analysis was appended); an `analysis_index`
anywhere, and positional counts under `completion`, through lists too, are refused (both
were left stale after a drop); `sample_size_repair` must be what `repair-sample-sizes`
writes, header, inputs, outcomes and counters included, on the root manifest, and an
Increment may hold none. Each refusal names the input, manifest and path. The repair
record's `flagged` ids are now filtered to the kept Analyses with its lines; they were
carried whole, naming replaced and dropped Analyses.
