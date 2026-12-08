"""Data for the interactive atlas explorer.

The explorer is drawn by the browser, not by the server.  A view that follows
the mouse needs a new picture many times a second, and PixelMap's server is one
process shared by every session: rendering there would cost a round trip per
frame and would make each user's dragging everybody's latency.  So the server
hands out *labels* and the browser does everything else (slicing, colours,
borders, the cross, hover names, zoom):

* :func:`coarse_volume` — the whole annotation, gzipped: as it is when it
  holds no more than :data:`COARSE_VOXELS` (allen_mouse_25um: 3.7 MB),
  subsampled otherwise (whs_sd_rat_39um, every other voxel: 0.8 MB).  Sent
  once when the explorer opens; from then on moving the cross or panning costs
  the server nothing.  It is what the views are drawn from while the cross is
  dragged, so its resolution is how sharp they are then.  Built once per atlas
  per process and shared by every session (0.1–2.5 s).
* :func:`plane_labels` — the labels of one view at the atlas's own resolution,
  for the rectangle on screen.  Asked for when the view comes to rest, if the
  atlas was subsampled, so a zoomed-in view is as sharp as the atlas allows.
  Reads only the chunks under that rectangle (5–60 ms).

Both carry *region indices* (``uint16``) rather than the atlas's label values,
which can be large and sparse: :func:`region_table` lists what each index is.

Everything is in the frames of :mod:`pixelmap.anatomy.transform`: positions are
``(AP, ML, DV)`` µm in the *stereotaxic* frame (the squished/tilted brain the
locator draws, in which the probe is straight), and a view is that brain cut by
a plane of constant ML (sagittal), AP (coronal) or DV (horizontal).
"""

from __future__ import annotations

import functools
import gzip
import threading
import zlib
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from pixelmap.anatomy.atlas import canonical_annotation, get_atlas
from pixelmap.anatomy.schematic import _gather_bounded
from pixelmap.anatomy.transform import AtlasWarp

#: ``(fixed, x, y)`` columns of ``(AP, ML, DV)`` for the sagittal, coronal and
#: horizontal views: the coordinate the plane holds constant, then the ones
#: running along the picture's horizontal and vertical axes.  The same layout
#: as the locator figure (:func:`pixelmap.anatomy.schematic.render_locator`).
VIEWS: tuple[tuple[int, int, int], ...] = ((1, 0, 2), (0, 1, 2), (2, 1, 0))

#: Voxels the subsampled volume may hold: 160 MB in the browser as ``uint16``.
#: Enough for allen_mouse_25um (77 M voxels) to be sent whole; the 39 µm rat
#: atlases keep every other voxel, allen_mouse_10um every third.
COARSE_VOXELS = 80_000_000
#: Pixels one call to :func:`plane_labels` may return (a 4K-wide view is less).
MAX_PLANE_PIXELS = 1_600_000
#: Subsampled volumes kept in memory, gzipped (a few MB each at most).
_COARSE_KEPT = 4

#: Index of everything outside the brain, and of a label the atlas does not
#: describe.  The atlas's own structures follow, from :data:`FIRST_REGION`.
OUTSIDE, UNKNOWN, FIRST_REGION = 0, 1, 2


@dataclass(frozen=True)
class RegionTable:
    """What each region index stands for; index ``i`` is row ``i`` of every field."""

    labels: np.ndarray            # atlas label of each index >= FIRST_REGION, sorted
    acronyms: tuple[str, ...]
    names: tuple[str, ...]
    rgb: tuple[tuple[int, int, int], ...]
    #: Index of the structure each one is part of in the atlas's hierarchy
    #: (``OUTSIDE`` for one at the top, or whose parent the atlas does not list).
    parents: tuple[int, ...] = ()

    def indices(self, labels: np.ndarray) -> np.ndarray:
        """Atlas label values → region indices (``uint16``), same shape."""
        labels = np.asarray(labels)
        if not self.labels.size:
            return np.where(labels == 0, OUTSIDE, UNKNOWN).astype(np.uint16)
        at = np.minimum(np.searchsorted(self.labels, labels), self.labels.size - 1)
        out = np.where(self.labels[at] == labels, at + FIRST_REGION, UNKNOWN)
        out[labels == 0] = OUTSIDE
        return out.astype(np.uint16)


@functools.lru_cache(maxsize=4)
def region_table(atlas_name: str) -> RegionTable:
    """The region indices of ``atlas_name``.

    Read from the atlas's structure list, not from the volume, so it costs
    nothing.  Memoised on the name and holds no atlas object (see
    :func:`pixelmap.anatomy.atlas._region_info_from_id` for why that matters).
    """
    structures = get_atlas(atlas_name).structures
    labels = sorted(int(label) for label in structures if int(label) != 0)
    if len(labels) > np.iinfo(np.uint16).max - FIRST_REGION:
        raise ValueError(f"{atlas_name} has too many structures for the explorer")
    acronyms, names, rgb = ["", "?"], ["outside the brain", "not in the atlas's structure list"], [
        (255, 255, 255), (200, 200, 200)]
    index_of = {label: FIRST_REGION + n for n, label in enumerate(labels)}
    parents = [OUTSIDE, OUTSIDE]
    for label in labels:
        entry = structures[label]
        # The path runs from the root down to the structure itself.
        path = entry.get("structure_id_path") or ()
        parent = index_of.get(int(path[-2]), OUTSIDE) if len(path) >= 2 else OUTSIDE
        parents.append(OUTSIDE if parent == index_of[label] else parent)
        acronyms.append(str(entry.get("acronym", f"id{label}")))
        names.append(str(entry.get("name", "")))
        triplet = entry.get("rgb_triplet", (200, 200, 200))
        rgb.append((int(triplet[0]), int(triplet[1]), int(triplet[2])))
    return RegionTable(np.asarray(labels, dtype=np.int64), tuple(acronyms), tuple(names),
                       tuple(rgb), tuple(parents))


@dataclass(frozen=True)
class CoarseVolume:
    """The annotation subsampled every ``stride`` voxels, as gzipped region indices.

    ``data`` unpacks to little-endian ``uint16`` in C order over ``shape``,
    which is ``(AP, DV, ML)`` like the annotation.  Voxel ``(a, d, m)`` is the
    atlas voxel ``(a, d, m) * stride + stride // 2``.
    """

    stride: int
    shape: tuple[int, int, int]
    data: bytes


_coarse: OrderedDict[str, CoarseVolume] = OrderedDict()
_coarse_lock = threading.Lock()


def coarse_stride(shape: tuple[int, int, int]) -> int:
    """The subsampling step that brings ``shape`` under :data:`COARSE_VOXELS`."""
    voxels = float(np.prod(shape, dtype=float))
    return max(1, int(np.ceil((voxels / COARSE_VOXELS) ** (1.0 / 3.0) - 1e-9)))


def coarse_volume(atlas_name: str) -> CoarseVolume:
    """The subsampled volume of ``atlas_name``, built on first use.

    Reads the whole annotation once, a slab at a time, keeping one voxel in
    ``stride**3`` and compressing as it goes: peak memory is one slab, and
    what is kept is the gzipped result.  Serialised, so that twenty sessions
    opening the explorer together build it once and not twenty times.
    """
    with _coarse_lock:
        kept = _coarse.get(atlas_name)
        if kept is not None:
            _coarse.move_to_end(atlas_name)
            return kept
        annotation, _ = canonical_annotation(atlas_name)
        table = region_table(atlas_name)
        k = coarse_stride(annotation.shape)
        half = k // 2
        packer = zlib.compressobj(6, zlib.DEFLATED, 16 + zlib.MAX_WBITS)  # a gzip stream
        packed = []
        for start, _stop, block in annotation._slabs():
            part = table.indices(block[(half - start) % k::k, half::k, half::k])
            packed.append(packer.compress(np.ascontiguousarray(part, dtype="<u2").tobytes()))
        packed.append(packer.flush())
        kept = CoarseVolume(k, tuple(len(range(half, int(n), k)) for n in annotation.shape),
                            b"".join(packed))
        _coarse[atlas_name] = kept
        while len(_coarse) > _COARSE_KEPT:
            _coarse.popitem(last=False)
        return kept


def to_atlas_affine(warp: AtlasWarp | None) -> tuple[np.ndarray, np.ndarray]:
    """``(matrix, offset)`` with ``atlas = matrix @ stereotaxic + offset`` (µm)."""
    if warp is None or warp.is_identity:
        return np.eye(3), np.zeros(3)
    offset = warp.to_atlas(np.zeros(3))
    matrix = np.stack([warp.to_atlas(axis) - offset for axis in np.eye(3)], axis=1)
    return matrix, offset


def frame_bounds(shape, resolution, warp: AtlasWarp | None) -> tuple[np.ndarray, np.ndarray]:
    """Bounding box ``(lo, hi)`` in the stereotaxic frame of a volume, µm.

    ``shape`` (voxels) and ``resolution`` (µm) are both in (AP, ML, DV) order.
    Arithmetic only: a new squish or tilt moves the box without the atlas
    being read again.
    """
    extent = (np.asarray(shape, dtype=float) - 1.0) * np.asarray(resolution, dtype=float)
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=float)
    corners = corners * extent
    if warp is not None and not warp.is_identity:
        corners = warp.from_atlas(corners)
    return corners.min(axis=0), corners.max(axis=0)


def stereotaxic_bounds(atlas_name: str, warp: AtlasWarp | None) -> tuple[np.ndarray, np.ndarray]:
    """Bounding box ``(lo, hi)`` of an atlas's volume in the stereotaxic frame, µm."""
    annotation, res = canonical_annotation(atlas_name)
    n_ap, n_dv, n_ml = annotation.shape
    return frame_bounds((n_ap, n_ml, n_dv), np.asarray(res, dtype=float)[[0, 2, 1]], warp)


def plane_labels(
    atlas_name: str,
    *,
    view: int,
    fixed_um: float,
    x0_um: float,
    y0_um: float,
    pitch_um: float,
    width: int,
    height: int,
    warp: AtlasWarp | None = None,
) -> np.ndarray:
    """Region indices on a regular grid of one view's plane.

    Pixel ``(row j, column i)`` is the point of the stereotaxic frame whose
    ``fixed`` coordinate is ``fixed_um`` and whose in-plane coordinates are
    ``x0_um + i * pitch_um`` and ``y0_um + j * pitch_um`` (see :data:`VIEWS`),
    read through ``warp`` at the nearest voxel.  Returns ``(height, width)``
    ``uint16``; points outside the volume are :data:`OUTSIDE`.
    """
    fixed_col, x_col, y_col = VIEWS[int(view)]
    width, height = int(width), int(height)
    if width < 1 or height < 1 or width * height > MAX_PLANE_PIXELS:
        raise ValueError(f"plane of {width} x {height} pixels is out of range")
    if not pitch_um > 0:
        raise ValueError("pitch must be positive")

    annotation, res = canonical_annotation(atlas_name)
    n_ap, n_dv, n_ml = annotation.shape
    res_c = np.asarray(res, dtype=float)[[0, 2, 1]]            # (AP, ML, DV) voxel size
    matrix, offset = to_atlas_affine(warp)
    origin = np.zeros(3)
    origin[fixed_col] = float(fixed_um)
    base = matrix @ origin + offset
    x = float(x0_um) + float(pitch_um) * np.arange(width)
    y = float(y0_um) + float(pitch_um) * np.arange(height)

    def _index(col):
        # Affine, so each atlas index is (constant + x term + y term): two 1D
        # ramps per axis rather than an (N, 3) point cloud.
        ramp = ((base[col] + y * matrix[col, y_col])[:, None]
                + (x * matrix[col, x_col])[None, :]) / res_c[col]
        return np.rint(ramp, out=ramp).astype(np.int32).ravel()

    ap, ml, dv = _index(0), _index(1), _index(2)
    inside = ((ap >= 0) & (ap < n_ap) & (dv >= 0) & (dv < n_dv) & (ml >= 0) & (ml < n_ml))
    labels = np.zeros(ap.size, dtype=annotation.dtype)
    if inside.any():
        labels[inside] = _gather_bounded(annotation, ap[inside], dv[inside], ml[inside])
    return region_table(atlas_name).indices(labels).reshape(height, width)


def pack_labels(indices: np.ndarray, *, compress: bool = True) -> bytes:
    """Region indices as little-endian ``uint16`` bytes, gzipped unless told not to."""
    raw = np.ascontiguousarray(indices, dtype="<u2").tobytes()
    return gzip.compress(raw, compresslevel=3, mtime=0) if compress else raw
