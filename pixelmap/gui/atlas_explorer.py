"""The advanced atlas explorer: an interactive orthogonal view of the atlas.

A button under the locator figure opens a window-filling view of the same
three sections (sagittal, coronal, horizontal) with a cross that can be
dragged on any of them, region names under the mouse, and a zoom that
sharpens as it goes in.  The probe is drawn on it: as lines from afar, and at
its real width, with its tip and electrodes, once the view is about a
centimetre across.  The explorer covers the anatomy panel, so it carries a
copy of the probe-placement controls (:mod:`pixelmap.gui.mirror`): the probe
and the atlas transformation can be changed without leaving it.

Who does what
-------------
The browser draws; the server answers a few kinds of message, the ones that
read the atlas off the event loop (see :mod:`pixelmap.anatomy.explorer` for
why and for costs):

``open``    → ``scene``: everything needed to draw and to explore without the
              server — the subsampled volume, the region table, the transform
              into the atlas, the probe.  Once per opening.
``detail``  → ``detail``: full-resolution labels for the rectangles on screen.
              Sent by the browser when the view has been still for a moment,
              never while dragging; a newer request replaces one still waiting.
``move_tip``  the *Move probe tip to cross* button: put the probe's tip at a
              point.  Answered like any other change of the probe, below.
``region_search`` → ``regions``: the regions of the atlas matching what was
              typed in *Highlight regions*, found by the search behind *Move
              probe tip to...* (:mod:`pixelmap.anatomy.search`).  Each comes
              with the region indices it is painted with, its own and its
              descendants', which is what the browser needs to outline it.
``highlights``  the *Highlight regions* list changed: the structure ids in it,
              in order.  Kept by the session, which is what a shareable link
              is made from; a scene carries them back (``highlights``), so
              that an explorer opened from a link, or after the page was
              reloaded from one, shows the same list.  No reply.
``close``     nothing to do: the explorer holds no state on the server besides
              the last scene's atlas and warp.
              → ``pose``: sent unasked while the explorer is open, whenever
              the probe, the landmark or the atlas transformation changes (from
              the explorer's own controls, or anything else): the part of a
              scene that depends on them, which is arithmetic.  The atlas
              itself is not sent again.
``figure``  → ``figure``: the locator figure at full size, when its small
              version in the side panel has been clicked.  Not the explorer's
              business, but this component is the session's only channel for
              binary data in both directions, so it carries that too.

:class:`AtlasExplorer` is the Panel component (its JavaScript is
``atlas_explorer.js``, next to this file); :func:`build_scene`,
:func:`build_pose`, :func:`build_detail` and
:func:`build_region_matches` are the replies, as plain functions of a
snapshot so they can run in a worker thread and be tested without a browser.
"""

from __future__ import annotations

import gzip
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import param
from panel.custom import Child, JSComponent

from pixelmap.anatomy import explorer
from pixelmap.anatomy.atlas import canonical_annotation, get_atlas
from pixelmap.anatomy.search import _region_label_ids, region_catalog, search_regions
from pixelmap.anatomy.transform import AtlasWarp, ProbePlacement

#: Physical size of a Neuropixels shank and of one electrode, µm.  Every probe
#: PixelMap knows shares them: a shank 70 µm wide and 24 µm thick, 10 mm from
#: the tip to the base, carrying 12 × 12 µm electrodes.
SHANK_WIDTH_UM = 70.0
SHANK_THICKNESS_UM = 24.0
SHANK_LENGTH_UM = 10_000.0
ELECTRODE_SIZE_UM = 12.0

#: Views one ``detail`` message may ask for: the three on screen.
_MAX_DETAIL_VIEWS = 3
#: Characters of a ``region_search`` query that are read.
_MAX_QUERY_CHARS = 200


class AtlasExplorer(JSComponent):
    """The explorer's button, and the window it opens.

    Messages from the browser are handed to ``handler`` (a callable taking the
    message, a ``dict``); replies go back with :meth:`send`.
    """

    label = param.String(default="Advanced atlas explorer 🔎")

    #: Shown beside the views while the explorer is open: the copy of the
    #: probe-placement controls.  Rendered by Panel, placed by the JavaScript.
    controls = Child(default=None, allow_None=True)

    _esm = Path(__file__).parent / "atlas_explorer.js"

    def __init__(self, handler=None, **params):
        super().__init__(**params)
        self._handler = handler

    def _handle_msg(self, data: Any) -> None:
        if self._handler is not None and isinstance(data, dict):
            self._handler(data)

    def send(self, message: dict) -> None:
        """Send a reply to the browser."""
        self._send_msg(message)


@dataclass(frozen=True)
class ExplorerRequest:
    """Everything a scene is built from, snapshotted on the event loop."""

    atlas_name: str
    placement: ProbePlacement
    entry_um: tuple | None                # insertion point, stereotaxic frame
    bregma_um: tuple | None               # where to draw the landmark, if any
    bregma_label: str
    # Shown coordinate = display_offset + display_sign * stereotaxic coordinate.
    display_offset: tuple = (0.0, 0.0, 0.0)
    display_sign: tuple = (1.0, 1.0, 1.0)
    relative_to: str | None = None        # name of the landmark, in landmark mode
    # For the legend, as the coordinate fields read: the tip's (AP, ML, DV) and
    # the insertion point's (AP, ML, depth along the shank).
    tip_label: tuple | None = None
    entry_label: tuple | None = None
    electrode_shanks: tuple = ()
    electrode_xs: tuple = ()
    electrode_ys: tuple = ()
    electrode_selected: tuple = ()
    tip_length_um: float = 0.0
    gzip: bool = True                     # False: the browser cannot gunzip
    # Structure ids of the regions highlighted in the explorer, in order.
    highlighted: tuple = ()

    @property
    def warp(self) -> AtlasWarp | None:
        warp = self.placement.warp
        return None if warp is None or warp.is_identity else warp


def _floats(values) -> list[float]:
    return [float(v) for v in values]


def _probe(request: ExplorerRequest) -> dict:
    """The probe in its own plane, and where that plane is in the brain.

    A point ``(x, y)`` of the probe (µm, see :mod:`pixelmap.anatomy.transform`)
    is at ``origin + x * ex + y * ey`` in the stereotaxic frame; the browser
    projects whatever it draws from there, so nothing here depends on the view.
    """
    placement = request.placement
    origin, along_x, along_y = placement.to_stereotaxic(
        np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
    xs = np.asarray(request.electrode_xs, dtype=float)
    shanks = np.asarray(request.electrode_shanks)
    centres = [
        float((xs[shanks == s].min() + xs[shanks == s].max()) / 2.0)
        for s in sorted(set(shanks.tolist()))
    ]
    return {
        "origin": _floats(origin),
        "ex": _floats(along_x - origin),
        "ey": _floats(along_y - origin),
        "shank_centres": centres,
        "shank_width": SHANK_WIDTH_UM,
        "shank_thickness": SHANK_THICKNESS_UM,
        # Along the shank, from the lowest electrode (y = 0): the tip below
        # it, the base above it.
        "tip_length": float(request.tip_length_um),
        "y_top": SHANK_LENGTH_UM - float(request.tip_length_um),
        "y_max": float(max(request.electrode_ys, default=0.0)),
        "electrode_size": ELECTRODE_SIZE_UM,
        "x": _floats(xs),
        "y": _floats(request.electrode_ys),
        "selected": [int(bool(s)) for s in request.electrode_selected],
    }


def build_pose(request: ExplorerRequest, shape, resolution) -> dict:
    """What a scene holds about the probe, the landmark and the atlas warp.

    The ``pose`` message, and that part of a scene.  ``shape`` and
    ``resolution`` are the volume's, in (AP, ML, DV) order, as a scene gives
    them.  Arithmetic on the snapshot, no atlas read: cheap enough for the
    event loop, on every change of the probe.
    """
    matrix, offset = explorer.to_atlas_affine(request.warp)
    lo, hi = explorer.frame_bounds(shape, resolution, request.warp)

    def _point(point):
        return None if point is None else _floats(point)

    return {
        "type": "pose",
        "to_atlas": {"matrix": _floats(matrix.ravel()), "offset": _floats(offset)},
        "bounds": {"lo": _floats(lo), "hi": _floats(hi)},
        "display": {
            "offset": _floats(request.display_offset),
            "sign": _floats(request.display_sign),
            "relative_to": request.relative_to,
        },
        "markers": {
            "tip": _floats(request.placement.tip_um),
            "entry": _point(request.entry_um),
            "bregma": _point(request.bregma_um),
            "bregma_label": request.bregma_label,
            "tip_label": _point(request.tip_label),
            "entry_label": _point(request.entry_label),
        },
        "probe": _probe(request),
    }


def build_scene(request: ExplorerRequest) -> dict:
    """The reply to ``open``.  Reads the atlas: run it in a worker thread."""
    name = request.atlas_name
    annotation, res = canonical_annotation(name)
    n_ap, n_dv, n_ml = annotation.shape
    coarse = explorer.coarse_volume(name)
    table = explorer.region_table(name)
    # Columns (AP, ML, DV) throughout, like every coordinate in a scene.
    resolution = _floats(np.asarray(res, dtype=float)[[0, 2, 1]])
    shape = [n_ap, n_ml, n_dv]
    return {
        **build_pose(request, shape, resolution),
        "type": "scene",
        "atlas": name,
        "resolution": resolution,
        "shape": shape,
        "coarse": {
            "stride": coarse.stride,
            "shape": list(coarse.shape),          # (AP, DV, ML), C order
            "gzip": bool(request.gzip),
            "data": coarse.data if request.gzip else gzip.decompress(coarse.data),
        },
        "regions": {
            "acronyms": list(table.acronyms),
            "names": list(table.names),
            "rgb": [c for triplet in table.rgb for c in triplet],
            # The hierarchy, for the 3D view: it draws the brain's major
            # divisions, which the browser picks from it.
            "parents": list(table.parents),
        },
        # The regions to highlight, as a ``regions`` reply lists them: those
        # the session holds, from the explorer's last opening or a share link.
        "highlights": region_entries(name, request.highlighted),
    }


def _finite(value) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("not a finite number")
    return number


def build_detail(atlas_name: str, warp: AtlasWarp | None, message: dict,
                 *, compress: bool = True) -> dict:
    """The reply to ``detail``.  Reads the atlas: run it in a worker thread.

    ``message`` comes from a browser, so nothing in it is trusted: a view that
    is malformed or asks for too much is left out of the reply, which the
    browser takes as "keep what you have".
    """
    views = []
    asked = message.get("views")
    for spec in (asked if isinstance(asked, list) else [])[:_MAX_DETAIL_VIEWS]:
        try:
            geometry = {
                "view": int(spec["view"]),
                "fixed": _finite(spec["fixed"]),
                "x0": _finite(spec["x0"]),
                "y0": _finite(spec["y0"]),
                "pitch": _finite(spec["pitch"]),
                "width": int(spec["width"]),
                "height": int(spec["height"]),
            }
            if not 0 <= geometry["view"] < len(explorer.VIEWS):
                raise ValueError("no such view")
            labels = explorer.plane_labels(
                atlas_name, view=geometry["view"], fixed_um=geometry["fixed"],
                x0_um=geometry["x0"], y0_um=geometry["y0"], pitch_um=geometry["pitch"],
                width=geometry["width"], height=geometry["height"], warp=warp)
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        views.append({**geometry, "gzip": compress,
                      "data": explorer.pack_labels(labels, compress=compress)})
    return {"type": "detail", "token": message.get("token"), "views": views}


def build_region_matches(atlas_name: str, message: dict) -> dict:
    """The reply to ``region_search``: the regions matching what was typed.

    The search is the one behind *Move probe tip to...*
    (:func:`pixelmap.anatomy.search.search_regions`), over the same list of
    structures, so both find the same regions in the same order.  A match
    carries ``indices``: the region indices (see
    :func:`pixelmap.anatomy.explorer.region_table`) of the structure and of
    everything below it in the hierarchy, since a parent structure is painted
    with its leaves.  Reads the structure list only, never the volume: cheap
    enough for the event loop.

    ``message`` comes from a browser: a query that is not text finds nothing.
    """
    query = message.get("query")
    query = query[:_MAX_QUERY_CHARS] if isinstance(query, str) else ""
    matches = []
    if query.strip():
        matches = _describe(atlas_name, search_regions(query, region_catalog(atlas_name)))
    return {"type": "regions", "token": message.get("token"), "matches": matches}


def region_entries(atlas_name: str, region_ids) -> list[dict]:
    """The structures with these ids, as a ``regions`` reply describes a match.

    In the order given; an id the atlas does not have is left out (a share
    link can be edited, or opened where the atlas is another version).  For a
    scene's ``highlights``.  Reads the structure list only when there are ids.
    """
    if not region_ids:
        return []
    by_id = {entry.atlas_id: entry for entry in region_catalog(atlas_name)}
    return _describe(atlas_name, [by_id[i] for i in region_ids if i in by_id])


def _describe(atlas_name: str, entries) -> list[dict]:
    """What the browser needs to list and outline each of ``entries``."""
    atlas = get_atlas(atlas_name)
    table = explorer.region_table(atlas_name)
    described = []
    for entry in entries:
        labels = np.asarray(_region_label_ids(atlas, entry.atlas_id), dtype=np.int64)
        indices = np.unique(table.indices(labels[labels != 0]))
        described.append({
            "id": entry.atlas_id,
            # Its own index, for its colour: UNKNOWN if the structure list
            # the table is made from does not hold it.
            "index": int(table.indices(np.asarray([entry.atlas_id]))[0]),
            "acronym": entry.acronym,
            "name": entry.name,
            "indices": [int(i) for i in indices if i >= explorer.FIRST_REGION],
        })
    return described
