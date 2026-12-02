"""Validate a Genotype Store's canonical variants, immutable inputs and adjustment arrays."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import zarr
from ogquery.ld.genotypes.layout import (
    ARRAYS,
    FEMALE,
    MALE,
    READABLE,
    ChromosomeSamples,
    axis_order_problem,
    check_input,
    chromosome_samples,
    fileset_indexes,
    known_sexes,
    mapped_arrays,
    mask_index,
    mask_selection_problem,
    open_filesets,
    samples_sha256,
    selected_iids,
    whole_number,
)
from ogquery.ld.genotypes.pgen import Genotypes

from opengwasdb.ld.format import VALIDATION_RULES, REncoding, conversion_typed, t_far
from opengwasdb.ld.genotypes.pvar import fileset_chromosomes
from opengwasdb.ld.store import Finding, layout
from opengwasdb.ld.store.validation import borrowed_problems, validate_group
from opengwasdb.variants.ploidy import NON_AUTOSOMES, OWN_STORE

_VARIANT_RULES = tuple(
    name
    for name in VALIDATION_RULES
    if name.startswith(("variants.", "alid_index."))
    or name
    in (
        "provenance.cpra_normal_form",
        "provenance.encoding",
        "provenance.distances",
        "provenance.threshold",
        "provenance.partner_threshold",
    )
)


def validate_sidecar(
    path: Path, root: zarr.Group, record: dict[str, Any], *, threads: int = 1
) -> dict[str, list[Finding]]:
    """Validate an unpublished candidate using the same checks as on-demand validation."""
    findings = validate_group(
        root, record, threads=threads, rules=_VARIANT_RULES, kind="genotype_store"
    )
    checks = {
        "genotypes.provenance": _metadata,
        "genotypes.inputs": _inputs,
        "genotypes.arrays": _arrays,
        "genotypes.masks": _masks,
    }
    for name, check in checks.items():
        findings[name] = []
        try:
            check(path, root, record)
        except (OSError, ValueError, TypeError, KeyError, IndexError) as failed:
            findings[name].append(Finding(name, str(path), str(failed)))
    return findings


def _metadata(path: Path, root: zarr.Group, record: dict[str, Any]) -> None:
    if root.metadata.zarr_format != 3 or "ld_store" in root.attrs:
        raise ValueError(f"{path}: needs Zarr v3 and only the genotype_store kind")
    if record["format_version"] not in READABLE:
        raise ValueError(f"{path}: unsupported Genotype Store version")
    for key in (
        "source",
        "panel",
        "adjustment",
        "variant_filters",
        "variants_dropped",
        "reference_assembly",
        "software",
        "build",
        "arrays",
        "filesets",
        "inputs",
    ):
        if not isinstance(record[key], (dict, list, str)):
            raise ValueError(f"{path}: invalid provenance {key}")
    if not record["filesets"]:
        raise ValueError(f"{path}: no pgen filesets recorded")
    _borrowed(path, record)
    floor = REncoding.of(record.get("encoding")).partner_code_floor(
        record["t_partner"], record["t_far"]
    )
    if record["partner_code_floor"] != floor:
        raise ValueError(f"{path}: partner_code_floor differs from the recorded thresholds")


def _borrowed(path: Path, record: dict[str, Any]) -> None:
    """A borrowed PC Check's record, held to its shape as an LD Store's is (ADR 0109, D5)."""
    for key, problem in borrowed_problems(record):
        raise ValueError(f"{path}: provenance {key}: {problem}")


def _inputs(path: Path, root: zarr.Group, record: dict[str, Any]) -> None:
    for fileset in record["filesets"]:
        for name in ("pgen", "psam", "pvar"):
            check_input(path, fileset[name], hashes=True)
    for pin in record["inputs"]:
        check_input(path, pin, hashes=True)


def _arrays(path: Path, root: zarr.Group, record: dict[str, Any]) -> None:
    arrays = mapped_arrays(path, record["arrays"])
    k, count = record["adjustment"]["k"], record["n_variants"]
    blocks = _basis_blocks(record)
    shapes = {"basis": (blocks[-1][1], k + 1), "projection": (count, k + 1)}
    for name in ARRAYS:
        file = path / "genotypes" / f"{name}.npy"
        if arrays[name].shape != shapes.get(name, (count,)):
            raise ValueError(f"{file}: shape does not match n, k and the Variant Set")
        if layout.file_sha256(file) != record["arrays"][name]["sha256"]:
            raise ValueError(f"{file}: SHA-256 changed")
    _bases(path, arrays["basis"], blocks, k)
    for first in range(0, count, 8192):
        block = {name: array[first : first + 8192] for name, array in arrays.items()}
        _values(path, block, len(record["filesets"]))


def _values(path: Path, block: dict[str, npt.NDArray[Any]], filesets: int) -> None:
    for name in ("projection", "norm"):
        if not np.isfinite(block[name]).all():
            raise ValueError(f"{path}: nonfinite {name}")
    if (block["norm"] <= 0).any():
        raise ValueError(f"{path}: nonpositive residual norm")
    if not np.isin(block["sign"], [-1, 1]).all():
        raise ValueError(f"{path}: invalid A1 sign")
    files = block["fileset"]
    if ((files < 0) | (files >= filesets)).any():
        raise ValueError(f"{path}: invalid fileset index")
    if (block["pgen_row"] < 0).any():
        raise ValueError(f"{path}: invalid pgen row")


def _bases(
    path: Path, basis: npt.NDArray[Any], blocks: list[tuple[int, int]], k: int
) -> None:
    """Each mask's block of `basis` is finite and orthonormal: (k + 1) columns, unit length."""
    for start, stop in blocks:
        q = basis[start:stop]
        if not np.isfinite(q).all() or not np.allclose(q.T @ q, np.eye(k + 1), atol=1e-12):
            raise ValueError(f"{path}: invalid covariate basis (rows {start} to {stop})")


def _basis_blocks(record: dict[str, Any]) -> list[tuple[int, int]]:
    """The rows of `basis.npy` each mask's basis takes, in order: one block of n rows for a
    store before 0.3.0, whose one axis every chromosome is read from (#538)."""
    n = int(record["panel"]["n"])
    if chromosome_samples(record) is None:
        return [(0, n)]
    blocks = [(int(m["basis_rows"][0]), int(m["basis_rows"][1])) for m in record["sample_masks"]]
    if not any(stop - start == n for start, stop in blocks):
        raise ValueError(f"no sample mask's basis holds the axis's n = {n} rows")
    return blocks


def _masks(path: Path, root: zarr.Group, record: dict[str, Any]) -> None:
    """A 0.3.0 store's sample masks and chromosomes (#538, ADR 0113), held to what it is:

    - each mask's samples are distinct positions on the axis, ascending, n of them, and its
      basis rows follow the one before; one mask is the whole axis, `panel.samples_sha256`'s;
    - it records exactly the chromosomes its variant table holds, each with its mask's n, and
      t_far = t_far(n, k) and both floors from it; only Y and MT are read from fewer samples, and
      Y from no female;
    - each fileset is read for its mask's samples, in the axis's order: its psam's IIDs, as it
      selects and orders them, are the axis's at the mask's positions (the axis being the
      selection of a fileset of the whole mask);
    - every row on a chromosome is in a fileset of that chromosome's mask;
    - against the sources, not the record alone: the axis is its fileset's psam's own order, Y's
      mask holds only samples the psams give as male, and MT's only samples with a chrM call
      (each read at every MT row the store holds).
    """
    held = chromosome_samples(record)
    if held is None:
        return
    n_axis, k = int(record["panel"]["n"]), int(record["adjustment"]["k"])
    masks = record["sample_masks"]
    _mask_shapes(path, masks, n_axis, record["panel"]["samples_sha256"])
    tables = [c["name"] for c in root["variants"].attrs["chromosomes"]]
    if set(held) != set(tables):
        raise ValueError(f"{path}: chromosomes recorded {sorted(held)}, held {sorted(tables)}")
    for chromosome in held.values():
        _chromosome(path, chromosome, record, n_axis, k)
    _fileset_masks(path, record, masks)
    _fileset_order(path, record, masks)
    _row_masks(path, root, record, {name: c.mask for name, c in held.items()})
    _effective_keeps(path, record, masks)
    if "Y" in held:
        _y_males(path, record, held["Y"].mask)
    if "MT" in held:
        _mt_calls(path, root, record)
    _sex_counts(path, record, held)


def _chromosome(
    path: Path, chromosome: ChromosomeSamples, record: dict[str, Any], n_axis: int, k: int
) -> None:
    """One chromosome's t_far and floors are its n's; only Y and MT are masked, Y no female."""
    name, threshold = chromosome.chromosome, t_far(chromosome.n, k)
    encoding = REncoding.of(record.get("encoding"))
    floors = (
        encoding.far_code_floor(threshold),
        encoding.partner_code_floor(record["t_partner"], threshold),
    )
    if (chromosome.t_far, chromosome.far_code_floor, chromosome.partner_code_floor) != (
        threshold, *floors
    ):
        raise ValueError(
            f"{path}: chromosome {name}'s t_far or floors are not those of its n "
            f"{chromosome.n} and k {k}: recorded {chromosome.t_far}, t_far(n, k) {threshold}"
        )
    if chromosome.n != n_axis and name not in OWN_STORE:
        raise ValueError(f"{path}: chromosome {name} is read from {chromosome.n} of the "
                         f"{n_axis} samples; only Y and MT are read from a mask")
    if name == "Y" and chromosome.females != 0:
        raise ValueError(f"{path}: chromosome Y's mask records {chromosome.females} females")


def _positions(samples: npt.NDArray[np.int64], n_axis: int) -> bool:
    """Whether `samples` are distinct positions of an `n_axis`-sample axis, ascending."""
    if not len(samples):
        return False
    ordered = len(samples) < 2 or bool((np.diff(samples) > 0).all())
    return ordered and samples.min() >= 0 and samples.max() < n_axis


def _mask_samples(path: Path, index: int, mask: dict[str, Any], n_axis: int) -> list[int]:
    """Mask `index`'s samples: its n of them, each a whole number, distinct positions of the
    axis, ascending."""
    where = f"sample mask {index}'s"
    samples = [whole_number(position, f"{where} sample") for position in mask["samples"]]
    n = whole_number(mask["n"], f"{where} n")
    if len(samples) != n or not _positions(np.array(samples, dtype=np.int64), n_axis):
        raise ValueError(f"{path}: {where} samples are not {n} distinct positions of the "
                         f"{n_axis}-sample axis, ascending")
    return samples


def _mask_shapes(path: Path, masks: list[dict[str, Any]], n_axis: int, axis_sha: str) -> None:
    at = 0
    for index, mask in enumerate(masks):
        samples = _mask_samples(path, index, mask, n_axis)
        if list(mask["basis_rows"]) != [at, at + len(samples)]:
            raise ValueError(f"{path}: sample mask {index}'s basis rows do not follow the last's")
        at += len(samples)
    if not any(m["n"] == n_axis and m["samples_sha256"] == axis_sha for m in masks):
        raise ValueError(f"{path}: no sample mask is the whole axis, panel.samples_sha256's")


def _read_iids(path: Path, fileset: dict[str, Any]) -> list[str]:
    """The IIDs a fileset is read for, in the order its columns are read (ogquery's
    `selected_iids`, which the reader's open checks a mask with too), its subset and order first
    judged whole numbers within their ranges (`fileset_indexes`, the open's check): Python would
    read a subset index of −771 as one counted from the end."""
    subset, order = fileset_indexes(fileset)
    return selected_iids(path / str(fileset["psam"]["path"]), subset, order)


def _fileset_masks(path: Path, record: dict[str, Any], masks: list[dict[str, Any]]) -> None:
    """Each fileset is read for its mask's samples: as many, and the same IIDs."""
    for fileset in record["filesets"]:
        mask = masks[_mask_of(fileset, masks)]
        read = _read_iids(path, fileset)
        if len(read) != mask["n"] or samples_sha256(read) != mask["samples_sha256"]:
            raise ValueError(
                f"{path}: {Path(fileset['pgen']['path']).name} is read for {len(read)} samples "
                f"that are not its sample mask {fileset['mask']}'s {mask['n']}: a sample outside "
                "a chromosome's mask is never read as a genotype"
            )


def _fileset_order(path: Path, record: dict[str, Any], masks: list[dict[str, Any]]) -> None:
    """Each fileset reads its samples in the axis's order: the axis's at its mask's positions,
    the axis being the selection of a fileset of the whole mask."""
    filesets = record["filesets"]
    whole = [f for f in filesets if masks[_mask_of(f, masks)]["n"] == record["panel"]["n"]]
    if not whole:
        raise ValueError(f"{path}: no fileset is read for the whole sample axis")
    problem = axis_order_problem(whole[0]["subset"], whole[0]["order"])
    if problem is not None:
        raise ValueError(
            f"{path}: {Path(whole[0]['pgen']['path']).name} sets the sample axis and {problem}; "
            "the axis is the psam's own order (ADR 0113, decision 1)"
        )
    axis = _read_iids(path, whole[0])
    for fileset in filesets:
        mask = masks[_mask_of(fileset, masks)]
        problem = mask_selection_problem(_read_iids(path, fileset), axis, mask["samples"])
        if problem is not None:
            raise ValueError(
                f"{path}: {Path(fileset['pgen']['path']).name}, sample mask {fileset['mask']}, "
                f"{problem}"
            )


def _mask_of(fileset: dict[str, Any], masks: list[dict[str, Any]]) -> int:
    """A fileset's mask index, by ogquery's one check (`mask_index`): a whole number naming a
    recorded mask, never −1 read as the last."""
    return mask_index(fileset["mask"], len(masks), f"{Path(fileset['pgen']['path']).name}'s mask")


def _effective_keeps(path: Path, record: dict[str, Any], masks: list[dict[str, Any]]) -> None:
    """Each fileset's mask is its recorded conversion's Effective Keep (ADR 0113, decision 2):
    the samples the Store records the conversion kept (`variant_filters.ploidy.conversions`, by
    pgen name). A fileset is judged by what its pvar holds (`fileset_chromosomes`), never by the
    rows the filters left of it: every fileset holding X, Y or MT needs its record, of that
    chromosome, a fileset of the whole axis or one every variant of which was filtered out too;
    and a fileset read for fewer than the axis with none is refused: only a Y or MT conversion's
    keep is a mask."""
    ploidy = record["variant_filters"].get("ploidy")
    conversions = {} if ploidy is None else dict(ploidy.get("conversions", {}))
    for fileset in record["filesets"]:
        made = conversions.get(Path(fileset["pgen"]["path"]).name)
        _effective_keep(path, record, fileset, masks, made)


def _effective_keep(
    path: Path,
    record: dict[str, Any],
    fileset: dict[str, Any],
    masks: list[dict[str, Any]],
    made: dict[str, Any] | None,
) -> None:
    """One fileset against its recorded conversion `made` (None when the Store records none)."""
    name, index = Path(fileset["pgen"]["path"]).name, _mask_of(fileset, masks)
    named = fileset_chromosomes(path / str(fileset["pvar"]["path"]), str(record["panel"]["id"]))
    holds: list[str] = [c for c in NON_AUTOSOMES if c in named]
    _restricted(path, name, named, masks[index]["n"], int(record["panel"]["n"]))
    if made is None:
        _unconverted(path, name, holds, index, masks[index]["n"], int(record["panel"]["n"]))
        return
    if not conversion_typed(made):
        raise ValueError(f"{path}: {name}'s recorded conversion {sorted(made)} is not a whole "
                         "record: a Conversion (Y, MT) or XDrops (X) with exactly its keys "
                         "(ld-store §7, ADR 0109)")
    if [made.get("chromosome")] != holds:
        raise ValueError(f"{path}: {name} holds {', '.join(holds) or 'no X, Y or MT'}, and "
                         f"its recorded conversion is chromosome {made.get('chromosome')!r}'s: "
                         "a fileset's conversion is its own chromosome's record (ADR 0109)")
    if made["samples_sha256"] != masks[index]["samples_sha256"]:
        raise ValueError(f"{path}: {name} is read for sample mask {index}, which is not its "
                         "recorded conversion's Effective Keep (their samples_sha256 differ; "
                         "ADR 0113, decision 2)")


def _restricted(path: Path, name: str, named: list[str], n: int, axis: int) -> None:
    """A fileset read for fewer samples than the axis holds Y or MT alone, by every label its pvar
    names, filtered out or not (ADR 0113, decision 3): an autosome or X read from a Y or MT
    conversion's Effective Keep would be counted over the wrong samples (review 538c round 2)."""
    other = sorted(set(named) - set(OWN_STORE))
    if n != axis and other:
        raise ValueError(f"{path}: {name} is read for {n} of the axis's {axis} samples and its "
                         f"pvar names {', '.join(other)}: a restricted fileset holds Y or MT "
                         "alone (ADR 0113, decision 3)")


def _unconverted(path: Path, name: str, holds: list[str], index: int, n: int, axis: int) -> None:
    """A fileset with no recorded conversion holds no X, Y or MT and is read for the whole axis."""
    if holds:
        held = f"holds {', '.join(holds)}"
    elif n != axis:
        held = f"is read for sample mask {index}, of {n} samples"
    else:
        return
    raise ValueError(f"{path}: {name} {held}, and the Store records no conversion of it: an X, "
                     "Y or MT fileset carries its conversion's record, and only a Y or MT "
                     "conversion's Effective Keep is a mask")


def _sex_counts(path: Path, record: dict[str, Any], held: dict[str, ChromosomeSamples]) -> None:
    """Each chromosome's recorded `males` and `females` are its mask's, counted from the psams'
    SEX (`known_sexes`, the sexes the build read): both null exactly when some sample of the mask
    has no known sex, never a count the samples do not give (#538, ADR 0113)."""
    sexes = known_sexes([path / str(f["psam"]["path"]) for f in record["filesets"]])
    masks = record["sample_masks"]
    read = {_mask_of(f, masks): f for f in reversed(record["filesets"])}
    for name, chromosome in held.items():
        if chromosome.mask not in read:
            raise ValueError(f"{path}: chromosome {name}'s sample mask {chromosome.mask} is "
                             "read by no fileset")
        coded = [sexes.get(iid) for iid in _read_iids(path, read[chromosome.mask])]
        counted: tuple[int | None, int | None] = (
            (None, None) if None in coded else (coded.count(MALE), coded.count(FEMALE))
        )
        if (chromosome.males, chromosome.females) != counted:
            raise ValueError(
                f"{path}: chromosome {name}'s mask records males {chromosome.males} and females "
                f"{chromosome.females}; its samples' psam SEX gives {counted[0]} and "
                f"{counted[1]} (null when some sample's sex is unknown)"
            )


def _y_males(path: Path, record: dict[str, Any], mask: int) -> None:
    """Y is read only for samples the store's psams give as male (`known_sexes`, the sexes the
    build read): a female has no Y, and the recorded `females` is the record's claim, not the
    source's (#538)."""
    sexes = known_sexes([path / str(f["psam"]["path"]) for f in record["filesets"]])
    for fileset in record["filesets"]:
        if _mask_of(fileset, record["sample_masks"]) != mask:
            continue
        others = [iid for iid in _read_iids(path, fileset) if sexes.get(iid) != MALE]
        if others:
            raise ValueError(
                f"{path}: chromosome Y's {Path(fileset['pgen']['path']).name} is read for "
                f"{len(others)} sample(s) its psams do not give as male (SEX {MALE}), such as "
                f"{', '.join(others[:3])}: Y is read from males alone (ADR 0113)"
            )


def _mt_calls(path: Path, root: zarr.Group, record: dict[str, Any]) -> None:
    """MT is read only for samples with a chrM call: each MT row the store holds is read for its
    mask's samples, and a sample with no call there is one the MT conversion leaves out (its
    complete-variant rule, ADR 0109 decision 13), so a mask holding one is refused (#538)."""
    (start, stop), = [
        (c["row_start"], c["row_stop"])
        for c in root["variants"].attrs["chromosomes"]
        if c["name"] == "MT"
    ]
    arrays = mapped_arrays(path, record["arrays"])
    files = np.asarray(arrays["fileset"][start:stop])
    rows = np.asarray(arrays["pgen_row"][start:stop])
    for index in np.unique(files).tolist():
        described = record["filesets"][index]
        (fileset,) = open_filesets(path, [described])
        with Genotypes(fileset) as genotypes:
            calls = genotypes.rows(rows[files == index])
        uncalled = np.flatnonzero((calls < 0).any(axis=0))
        if len(uncalled):
            read = _read_iids(path, described)
            raise ValueError(
                f"{path}: chromosome MT's {fileset.pgen.name} is read for {len(uncalled)} "
                f"sample(s) with no chrM call at some of its rows, such as "
                f"{', '.join(read[int(i)] for i in uncalled[:3])}: MT is read from the samples "
                "with a chrM call alone (ADR 0113)"
            )


def _row_masks(
    path: Path, root: zarr.Group, record: dict[str, Any], mask_of: dict[str, int]
) -> None:
    rows = mapped_arrays(path, record["arrays"])["fileset"]
    masks = record["sample_masks"]
    of_fileset = np.array([_mask_of(f, masks) for f in record["filesets"]], dtype=np.int64)
    for chromosome in root["variants"].attrs["chromosomes"]:
        used = np.unique(rows[chromosome["row_start"] : chromosome["row_stop"]])
        if ((used < 0) | (used >= len(of_fileset))).any():
            raise ValueError(f"{path}: invalid fileset index on chromosome {chromosome['name']}")
        if (of_fileset[used] != mask_of[chromosome["name"]]).any():
            raise ValueError(f"{path}: a row of chromosome {chromosome['name']} is in a fileset "
                             "read for another sample mask")
