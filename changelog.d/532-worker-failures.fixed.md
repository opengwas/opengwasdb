- **A chromosome that fails on a `convert-legacy` worker is named, with its error whole (#532).**
  `ValidationFailed` could not be rebuilt from its pickle, so a refusal on a worker process broke
  the pool (`BrokenProcessPool`). The rule, where it broke and the chromosome were lost; this
  ended the 3 December 2026 conversion after 10 h. Now it pickles from its findings, and any
  worker error that cannot cross arrives as its type, message and traceback. The failure names
  its chromosome. No chromosome is started after one fails, and those running are let close, so
  a resume reuses them.
