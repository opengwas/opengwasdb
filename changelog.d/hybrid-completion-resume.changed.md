`complete-hybrid`'s band write sizes its worker pool for the band holding the most panel
crossovers (#594, the #593 review): each crossover costs a worker 256 bytes beside the band's
own cells (its indices, its gathered observation, the codes it is judged and coded by and
its side-table entries) and the parent 36 bytes of the band's result, counted from the
placed cells' rows alone. A 200,000-row band of 2,514 Analyses holding 200 million
crossovers was budgeted at 16.36 GB a worker, under the 18.65 GB its values, codes and
crossover arrays take; it is now budgeted at 67.6 GB, so a host that fits two
crossover-free bands runs it alone. Each shard is still written once.

`complete-hybrid-resume` now resumes past the LD blocks (#594). The checkpoint records each
unit of the work after them as it finishes -- the Dense merge, each Dense band, the side
tables, the Dense records, the Dense Top-Hit Index, and the Hybrid's own phases -- and keeps
the staged release they were written into. A resume reuses every recorded unit and band,
checked by size and mtime and never written again, and replays only the unit it was
interrupted in, a band in flight written again whole; the release is the uninterrupted
run's. Before, everything after the blocks was redone. A resume is refused by name, with
its recovery (remove `finalisation/` and `staged/` from the checkpoint to resume from the
blocks, or `--overwrite`), where the record was made under another package version or
parameters, a recorded file is gone or changed, or a record is torn; and where another run
holds the checkpoint, or its release was already published; these checks hold too for a
resume killed after the Hybrid finished, with only its publication left, which decodes the
Overflow only where a source built before #568 needs its floors. A checkpoint from before this
version resumes from its blocks as it did.

One run works a destination at a time: `complete-hybrid` and `complete-hybrid-resume` hold
a lock file beside the checkpoint (`.<name>.checkpoint.lock`) from before `--overwrite` may
discard a checkpoint until their own is removed, so an overwrite can no longer delete a
checkpoint a running completion or resume is writing; a second run is refused at once. A
resume reads its checkpoint only under that lock, and refuses one not named for its
destination. A staged release whose commit fails -- another release published at the
destination meanwhile, say -- is kept in the checkpoint rather than discarded, and a kill as
a resume adopts it no longer strands it. The fork pools' workers now die with their parent
on Linux, so a completion killed outright leaves no worker writing or holding its lock,
whichever thread of the caller ran it. A completion interrupted any other way -- Ctrl-C as
it takes a band's result, an error -- joins its workers, the work in flight finished, before
it keeps its staged release or lets go of the destination, so no worker of it writes after
another run takes the destination. Ctrl-C while it waits for them -- a second press --
is held back and logged until they have exited, so a staged release is never handed back
under a worker still writing it; kill the process (SIGTERM) to stop at once. A lock still held by a process the run forked is kept,
and the destination refused, until that process exits. An interrupted completion's
checkpoint now holds its staged release, as large as the release so far, until it is
resumed or discarded.

A resume holds the record to the code it runs, not only the installed version: an editable
checkout switched to other code is refused by name (`implementation`), so bands written by
one revision are never published beside another's; any change to the package refuses a
resume, as an upgrade does. A process whose checkout is switched after it loaded the
completion -- before its run, or during its LD blocks -- records and publishes nothing of its
finalisation and is refused (`ImplementationChanged`): run it again in a fresh process. It also holds the source's files outside its Dense Component --
the Overflow's shards among them -- by size and mtime to what the run that began the record
found, before reusing anything, so a shard truncated or removed since is refused by name
even where only the publication was left and nothing is decoded. A record made before this
version (format 1) is refused; remove its `finalisation/` and `staged/` to resume from the
blocks. Past the side tables a resume reads each band's record for its counts alone, not
its side-table entries. A resume given its checkpoint through a symlink publishes and
removes the checkpoint linked to, rather than failing after it published.
