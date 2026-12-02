#!/usr/bin/env python3
"""Check an atlas's reference entry against a file of calibration points.

A reference entry (``pixelmap.anatomy.atlas.reference_params``) is the bregma,
per-axis squish and tilt the GUI fills in when an atlas is selected: it decides
where coordinates typed from bregma land in the atlas.  This script measures
how well an entry does that, and what the best entry would be, from a csv of
calibration points: places of the brain given both in the stereotaxic frame
and in atlas µm.

Usage::

    python scripts/check_atlas_reference.py [calibration_points.csv]
        [--atlas NAME ...] [--expected atlases.json]

The csv defaults to ``atlas_handoff/calibration_points.csv`` at the repository
root.  Its columns are ``stereotaxic_ap_mm``, ``stereotaxic_ml_right_mm``,
``stereotaxic_dv_mm`` (mm from bregma: AP positive anterior, ML positive to
the animal's right, DV positive ventral), then ``<atlas>_ap_um``,
``<atlas>_ml_um``, ``<atlas>_dv_um`` for each atlas: the same place in that
atlas's canonical (AP, ML, DV) µm.  Every atlas with such columns is checked,
or only those named with ``--atlas``.

For each atlas it prints

* the **error of the entry**: the distance between where the entry puts each
  point's stereotaxic coordinates and where they really are — median, 95th
  percentile and maximum, in mm.  Computed with PixelMap's own classes, the
  way the GUI does it: ``AtlasWarp(entry).from_atlas(atlas_um)``, then
  ``atlas_to_bregma_um(..., dv_squish=1, tilt_deg=0)``;
* a **free least-squares fit** of the seven numbers of an entry (bregma AP /
  ML / DV, three squishes, tilt) to the points, and its error.

The model, on (AP, ML, DV) with AP positive posterior, ML positive left and DV
positive ventral::

    stereotaxic offset from bregma = R(tilt) · diag(squish) · (atlas µm − bregma)
    R(tilt) = [[cos, 0, −sin], [0, 1, 0], [sin, 0, cos]]

With ``--expected`` (default: ``atlases.json`` beside the csv, when there is
one) it also compares the entry in the code and the measured error with the
ones recorded in that file.

Exit status: 0 when every entry agrees with the fit within rounding (and with
the recorded values, when given), 1 otherwise, 2 when there is nothing to
check.  An entry is expected to be the fit *rounded* — tilt to 0.1°, squish to
0.01 — so "agrees" means within those steps, not equal.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = ROOT / "atlas_handoff" / "calibration_points.csv"

_STEREO_COLUMNS = ("stereotaxic_ap_mm", "stereotaxic_ml_right_mm", "stereotaxic_dv_mm")

#: How far a fitted number may be from the entry's and still count as the same
#: entry before rounding.  Tilt is rounded to 0.1° and squish to 0.01; AP
#: squish is set to exactly 1 where the fit only recovers the nominal voxel
#: size, a 0.2 % effect.  Bregma moves with the other six numbers (a tilt
#: rounded by 0.05° shifts it by tens of µm), hence the wider margin.
TOLERANCE = {"tilt_deg": 0.1, "squish": 0.01, "bregma_um": 100.0}
#: Agreement required between a measured error and a recorded one, in mm.
ERROR_TOLERANCE_MM = 0.002


def load_points(path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Read a calibration csv.

    Returns ``(typed_um, atlas_um)``: the stereotaxic coordinates in PixelMap's
    typed convention — ``(ap, ml, dv)`` µm from bregma, AP positive anterior,
    ML positive towards the atlas's left, DV positive ventral — as an
    ``(N, 3)`` array, and per atlas the ``(N, 3)`` canonical (AP, ML, DV) µm
    of the same places.
    """
    with open(path, newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"{path} holds no calibration point")
    columns = list(rows[0])
    missing = [c for c in _STEREO_COLUMNS if c not in columns]
    if missing:
        raise ValueError(f"{path} lacks the column(s) {', '.join(missing)}")

    def column(name: str) -> np.ndarray:
        return np.array([float(row[name]) for row in rows])

    ap_mm, ml_right_mm, dv_mm = (column(c) for c in _STEREO_COLUMNS)
    # The file counts ML positive to the animal's right; PixelMap's fields
    # count it positive towards higher atlas ML, which is the animal's left.
    typed_um = np.column_stack([ap_mm, -ml_right_mm, dv_mm]) * 1000.0

    atlases = [c[: -len("_ap_um")] for c in columns if c.endswith("_ap_um")]
    atlas_um = {
        name: np.column_stack([column(f"{name}_{axis}_um") for axis in ("ap", "ml", "dv")])
        for name in atlases
    }
    return typed_um, atlas_um


def entry_errors_mm(entry: dict, atlas_um: np.ndarray, typed_um: np.ndarray) -> np.ndarray:
    """Per point, how far the entry puts it from its stereotaxic coordinates (mm).

    Goes through PixelMap's own transform, in the direction the GUI shows a
    place of the atlas back to the user: warp the atlas about bregma, then
    read the offset from bregma.
    """
    from pixelmap.anatomy.transform import AtlasWarp, atlas_to_bregma_um

    bregma = tuple(float(c) for c in entry["bregma_um"])
    warp = AtlasWarp(
        bregma_um=bregma,
        ap_squish=float(entry.get("ap_squish", 1.0)),
        ml_squish=float(entry.get("ml_squish", 1.0)),
        dv_squish=float(entry.get("dv_squish", 1.0)),
        tilt_deg=float(entry.get("tilt_deg", 0.0)),
    )
    stereotaxic = warp.from_atlas(np.asarray(atlas_um, dtype=float))
    typed = np.array([
        atlas_to_bregma_um(tuple(point), bregma_um=bregma, dv_squish=1.0, tilt_deg=0.0)
        for point in stereotaxic
    ])
    return np.linalg.norm(typed - np.asarray(typed_um, dtype=float), axis=1) / 1000.0


def summarise_mm(errors_mm: np.ndarray) -> dict[str, float]:
    """Median, 95th percentile and maximum of a set of errors."""
    return {
        "median": float(np.median(errors_mm)),
        "p95": float(np.percentile(errors_mm, 95)),
        "max": float(np.max(errors_mm)),
    }


def _fit_at_tilt(tilt_deg: float, atlas_um: np.ndarray, offsets: np.ndarray):
    """Best squish and bregma for a fixed tilt, and the squared error left.

    Undoing the rotation on the stereotaxic side leaves, per axis, a straight
    line: ``offset_k = squish_k · atlas_k − squish_k · bregma_k``.
    """
    theta = np.deg2rad(tilt_deg)
    c, s = np.cos(theta), np.sin(theta)
    rotate = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
    unrotated = offsets @ rotate  # row-vector form of rotate.T @ offset
    squish, bregma, residual = np.empty(3), np.empty(3), 0.0
    for axis in range(3):
        slope, intercept = np.polyfit(atlas_um[:, axis], unrotated[:, axis], 1)
        squish[axis] = slope
        bregma[axis] = -intercept / slope
        residual += float(np.sum(
            (slope * atlas_um[:, axis] + intercept - unrotated[:, axis]) ** 2))
    return squish, bregma, residual


def fit_reference(atlas_um: np.ndarray, typed_um: np.ndarray) -> dict:
    """Least-squares fit of a whole reference entry to calibration points.

    Seven free numbers: bregma (AP, ML, DV), the three squishes, the tilt.
    For a given tilt the other six have a closed form (:func:`_fit_at_tilt`),
    so the fit is a one-dimensional search over the tilt: a 1° scan of ±45°,
    then a golden-section refinement around the best degree.

    Returns a dict shaped like an entry of ``_ATLAS_REFERENCE``.
    """
    atlas_um = np.asarray(atlas_um, dtype=float)
    typed_um = np.asarray(typed_um, dtype=float)
    # Typed AP is positive anterior; the model's is positive posterior, like
    # the atlas axis.
    offsets = typed_um * np.array([-1.0, 1.0, 1.0])

    def cost(tilt_deg: float) -> float:
        return _fit_at_tilt(tilt_deg, atlas_um, offsets)[2]

    scan = np.arange(-45.0, 45.5, 1.0)
    best = float(scan[int(np.argmin([cost(t) for t in scan]))])
    low, high = best - 1.0, best + 1.0
    ratio = (np.sqrt(5.0) - 1.0) / 2.0
    while high - low > 1e-6:
        a, b = high - ratio * (high - low), low + ratio * (high - low)
        if cost(a) < cost(b):
            high = b
        else:
            low = a
    tilt = (low + high) / 2.0
    squish, bregma, _ = _fit_at_tilt(tilt, atlas_um, offsets)
    return {
        "bregma_um": tuple(float(b) for b in bregma),
        "ap_squish": float(squish[0]),
        "ml_squish": float(squish[1]),
        "dv_squish": float(squish[2]),
        "tilt_deg": float(tilt),
    }


def disagreements(entry: dict, fit: dict) -> list[str]:
    """Where a fit differs from an entry by more than rounding explains."""
    out = []
    delta = abs(fit["tilt_deg"] - float(entry.get("tilt_deg", 0.0)))
    if delta > TOLERANCE["tilt_deg"]:
        out.append(f"tilt differs by {delta:.2f}°")
    for key in ("ap_squish", "ml_squish", "dv_squish"):
        delta = abs(fit[key] - float(entry.get(key, 1.0)))
        if delta > TOLERANCE["squish"]:
            out.append(f"{key} differs by {delta:.3f}")
    for axis, fitted, stated in zip(("AP", "ML", "DV"), fit["bregma_um"], entry["bregma_um"]):
        delta = abs(fitted - float(stated))
        if delta > TOLERANCE["bregma_um"]:
            out.append(f"bregma {axis} differs by {delta:.0f} µm")
    return out


def recorded(expected: dict, atlas: str) -> tuple[dict | None, dict | None]:
    """``(reference entry, expected error)`` recorded for ``atlas`` in atlases.json."""
    reference = None
    if atlas in expected.get("atlases", {}):
        reference = expected["atlases"][atlas].get("reference")
    elif expected.get("existing_atlas", {}).get("measured_on") == atlas:
        reference = expected["existing_atlas"].get("reference")
    errors = expected.get("calibration_points", {}).get("expected_error_mm", {}).get(atlas)
    return reference, errors


_ENTRY_KEYS = ("bregma_um", "ap_squish", "ml_squish", "dv_squish", "tilt_deg")


def entry_differences(entry: dict, reference: dict) -> list[str]:
    """Numbers of the entry in the code that are not the recorded ones."""
    out = []
    for key in _ENTRY_KEYS:
        ours, theirs = entry.get(key), reference.get(key)
        if key == "bregma_um":
            ours, theirs = tuple(map(float, ours)), tuple(map(float, theirs))
        if ours != theirs:
            out.append(f"{key} is {ours} in the code, {theirs} in the file")
    if bool(entry.get("defined")) != bool(reference.get("defined")):
        out.append(f"'defined' is {bool(entry.get('defined'))} in the code, "
                   f"{bool(reference.get('defined'))} in the file")
    return out


def _describe(entry: dict) -> str:
    ap, ml, dv = entry["bregma_um"]
    return (f"bregma ({ap:.1f}, {ml:.1f}, {dv:.1f}) µm   "
            f"squish {entry['ap_squish']:.4g} / {entry['ml_squish']:.4g} / "
            f"{entry['dv_squish']:.4g}   tilt {round(entry['tilt_deg'], 2) + 0.0:.2f}°")


def _errors(summary: dict[str, float]) -> str:
    return (f"median {summary['median']:.3f}   95 % {summary['p95']:.3f}   "
            f"max {summary['max']:.3f} mm")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", nargs="?", default=str(DEFAULT_CSV),
                        help="calibration points (default: %(default)s)")
    parser.add_argument("--atlas", action="append", default=None,
                        help="check only this atlas (repeatable)")
    parser.add_argument("--expected", default=None,
                        help="atlases.json to compare with "
                             "(default: the one beside the csv, if any)")
    args = parser.parse_args(argv)

    from pixelmap.anatomy.atlas import reference_params

    csv_path = Path(args.csv)
    if not csv_path.is_file():
        print(f"error: {csv_path} does not exist", file=sys.stderr)
        return 2
    typed_um, atlas_um = load_points(csv_path)
    names = args.atlas or list(atlas_um)
    unknown = [name for name in names if name not in atlas_um]
    if unknown:
        print(f"error: no columns for {', '.join(unknown)} in {csv_path}", file=sys.stderr)
        return 2

    expected_path = Path(args.expected) if args.expected else csv_path.with_name("atlases.json")
    expected = json.loads(expected_path.read_text()) if expected_path.is_file() else {}

    problems = 0
    for name in names:
        points = atlas_um[name]
        print(f"{name}  ({len(points)} points)")
        fit = fit_reference(points, typed_um)
        fit_summary = summarise_mm(entry_errors_mm(fit, points, typed_um))
        entry = reference_params(name)
        notes: list[str] = []
        if entry is None:
            print("  entry  none in pixelmap.anatomy.atlas")
            notes.append("there is no reference entry for this atlas")
        else:
            summary = summarise_mm(entry_errors_mm(entry, points, typed_um))
            status = "defined" if entry.get("defined") else "estimate"
            print(f"  entry  {_describe(entry)}   [{status}]")
            print(f"         {_errors(summary)}")
            notes += disagreements(entry, fit)
            reference, errors = recorded(expected, name)
            if reference is not None:
                notes += entry_differences(entry, reference)
            if errors is not None:
                notes += [
                    f"{key} error is {summary[key]:.3f} mm, recorded {errors[key]:.3f} mm"
                    for key in ("median", "p95", "max")
                    if abs(summary[key] - float(errors[key])) > ERROR_TOLERANCE_MM
                ]
        print(f"  fit    {_describe(fit)}")
        print(f"         {_errors(fit_summary)}")
        if notes:
            problems += 1
            for note in notes:
                print(f"  DIFFERS: {note}")
        else:
            print("  ok: the entry is the fit, within rounding")
        print()
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
