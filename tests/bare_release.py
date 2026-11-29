"""The identity a test names for a bare grid, sequence, axis or index (ogquery#13).

A Store Release's readers learn which release they read from its `manifest.json`, so every
index they take is scoped to it. A test that writes a bare `data.zarr`, an axis directory
or a Top-Hit Index with no manifest beside it says which release that is instead, as a
builder does for the release it has not finished writing.
"""

from opengwasdb.store_reader.guard import ReleaseIdentity

BARE = ReleaseIdentity("bare-store", "bare-release")
