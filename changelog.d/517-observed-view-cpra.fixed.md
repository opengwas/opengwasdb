- **The Observed-View Check validates 0.4.0 Dense and Hybrid completions by
  CPRA (issue #517, ADR 0108).** A mismatch in the recorded Byte Genome or
  an unreadable CPRA sidecar refuses the check. A Hybrid verdict lists
  dropped 0.4.0 shared rows as `dropped_cpras`.
