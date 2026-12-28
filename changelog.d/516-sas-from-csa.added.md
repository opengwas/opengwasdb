- **`opengwasdb ld panukb-panel --ancestry SAS` builds a SAS panel from Pan-UKB's CSA group (issue
  #516, ADR 0121).** The panel can be joined with the HGDP+1kGP SAS panel's X, Y and MT, and
  completed against; its source still names `UKBB.CSA.ldadj`. `--ancestry CSA` is refused.
