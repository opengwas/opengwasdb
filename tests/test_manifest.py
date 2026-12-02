import json

import pytest

from opengwasdb.store_reader.enums import AssociationCoverage
from opengwasdb.store_reader.manifest import StoreManifest


def _write_manifest(tmp_path, **overrides):
    """The minimal manifest a release must carry, written to `tmp_path`.

    The `encoding` block is part of the minimum (spec §6a): it is required of
    every release, so a fixture that omits it is not a smaller manifest but an
    unreadable one.
    """
    manifest = {
        "store_id": "example",
        "release_id": "observed-1",
        "format_version": "0.1.0",
        "primary_layout": "dense",
        "association_coverage": "full",
        "completion_state": "observed_only",
        "reference_assembly": "GRCh37",
        "encoding": {
            "version": 3,
            "z": {"kind": "int16_fixed", "scale": 1024},
            "se": {"kind": "float16"},
            "eaf": {"kind": "absent"},
        },
        **overrides,
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_manifest_reading_full_gives_gwas_without_rewriting_it(tmp_path):
    """Every release built before #298 says `full`. It still opens, and reads
    as the value #298 renamed it to, so no published Store needs a rewrite."""
    _write_manifest(tmp_path, association_coverage="full")

    loaded = StoreManifest.load(tmp_path)

    assert loaded.association_coverage is AssociationCoverage.GWAS
    # A build writes `gwas`; the legacy spelling is read, never propagated.
    assert loaded.to_dict()["association_coverage"] == "gwas"


def test_unknown_association_coverage_is_refused(tmp_path):
    """The vocabulary is closed: a value outside it is an error, never a
    default standing in for it."""
    _write_manifest(tmp_path, association_coverage="something_else")

    with pytest.raises(ValueError, match="something_else"):
        StoreManifest.load(tmp_path)


