- **A Hybrid build checkpointed by an earlier engine must be started again.** This
  release resumes only a format-12 Hybrid checkpoint; one written by an earlier engine
  (format 9 or before) is refused at resume, naming the format it records. Its spills
  and Admission record parts were routed and counted without #540's re-signed lifts,
  #542's verified unplaced rows and #543's far-lift drops. Run the build again with
  `--checkpoint`.
