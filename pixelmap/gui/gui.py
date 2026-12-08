"""
Interactive GUI for Neuropixels Channelmap Generation
Using Bokeh for better interactivity with hover, click, and rectangular selection
"""

import asyncio
import base64
import contextlib
import functools
import json
import logging
import math
import re
import threading
import weakref
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, replace
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any, NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import panel as pn
import param
from bokeh import events
from bokeh.core.properties import validate
from bokeh.models import (
    BoxSelectTool,
    ColorBar,
    ColumnDataSource,
    CustomJS,
    HoverTool,
    LinearColorMapper,
    PanTool,
    Range1d,
    ResetTool,
    TapTool,
    Title,
    WheelZoomTool,
)
from bokeh.palettes import Viridis256
from bokeh.plotting import figure
from bokeh.util.logconfig import basicConfig

from pixelmap import __version__, backend, error_reporting
from pixelmap.analytics import AnalyticsSessionTracker
from pixelmap.anatomy import atlas as anatomy_atlas
from pixelmap.anatomy.extra_atlases import ExtraAtlasError
from pixelmap.anatomy.regions import surface_point_um
from pixelmap.anatomy.schematic import render_locator
from pixelmap.anatomy.search import (
    region_catalog,
    region_span_along_shank,
    region_target_um,
    search_regions,
)
from pixelmap.anatomy.transform import (
    AtlasWarp,
    ProbePlacement,
    atlas_to_bregma_um,
    bregma_to_atlas_um,
    probe_axis_up,
)
from pixelmap.anatomy.visualization import band_acronyms_at, compute_region_bands
from pixelmap.constants import (
    IMRO_FORMATS_WITH_GAINS,
    LEGACY_INT_TO_IMRO_FORMAT,
    PROBE_FEATURES,
    PROBE_TYPE_MAP,
    REF_ELECTRODES,
    WIRING_FILE_MAP,
    SUPPORTED_1shank_PRESETS,
    SUPPORTED_4shanks_PRESETS,
    SUPPORTED_QuadBase_PRESETS,
)
from pixelmap.error_reporting import guarded
from pixelmap.error_reporting import notify as _notify
from pixelmap.gui.atlas_explorer import (
    AtlasExplorer,
    ExplorerRequest,
    build_detail,
    build_pose,
    build_region_matches,
    build_scene,
)
from pixelmap.gui.mirror import mirror
from pixelmap.types import Electrode
from pixelmap.utils import imro, survey, url_share
from pixelmap.utils.survey import default_survey_range

## Configure logging
basicConfig(level=logging.ERROR)  # no warnings

# Paths to assets
WIRING_MAPS_DIR = Path(__file__).resolve().parent.parent / "wiring_maps"
GUI_ASSETS_DIR = Path(__file__).resolve().parent / "assets"

# Default port
DEFAULT_PORT = 5007

# Enable Panel extensions.
#
# This module-level call is for notebook/library use. `create_app` repeats it
# per session -- see the note there.
PANEL_EXTENSIONS = ("tabulator",)
pn.extension(*PANEL_EXTENSIONS, notifications=True)




@functools.lru_cache(maxsize=16)
def _asset_data_uri(filename: str) -> str:
    """Inline a GUI asset as a ``data:`` URI so HTML panes can show it.

    Panel doesn't serve ``assets/`` over HTTP, and these icons are a few KB
    each, so embedding them keeps the in-GUI documentation self-contained.
    Returns ``""`` for a missing file, so a stray asset costs an empty image
    rather than a failed page render.
    """
    path = GUI_ASSETS_DIR / filename
    try:
        b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
    except OSError:
        return ""
    return f"data:image/png;base64,{b64}"


def _darken_hex(hex_color: str, factor: float = 0.6) -> str:
    """Return ``hex_color`` darkened by ``factor`` (0=black, 1=unchanged)."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    r, g, b = (max(0, min(255, int(c * factor))) for c in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


def _fval(widget, default: float = 0.0) -> float:
    """Read a numeric widget's value, tolerating an empty box.

    ``FloatInput.value`` is None-able and the browser sends ``null`` when the
    user clears the field, so a bare ``float(w.value)`` raises inside whatever
    watcher happens to be running.
    """
    v = widget.value
    return default if v is None else float(v)


_BUTTON_COMPUTE = "Compute anatomical overlay 🧠"
# The locator figure is saved twice, at two resolutions, at two moments:
#
# * on every overlay compute, small, for the side panel (320 px wide on
#   screen; this is 750 px, enough for a high-density screen). That happens
#   on every pose edit, so it has to stay cheap: about 0.05 s and 40 KB.
# * when the user clicks it, large, for the enlarged view that fills the
#   window (2250 x 2000 px): 0.3 s and 150-250 KB. Only then, because clicks
#   are rare and pose edits are not; the enlarged view shows the small image
#   until the large one arrives.
#
# Both as WebP: a third of the size of the same picture as PNG.
_LOCATOR_PANEL_DPI = 200
_LOCATOR_ZOOM_DPI = 600


def _figure_image(fig, dpi: int) -> tuple[str, bytes]:
    """``(mime type, bytes)`` of a matplotlib figure saved at ``dpi``."""
    buf = BytesIO()
    try:
        fig.savefig(buf, format="webp", bbox_inches="tight", dpi=dpi,
                    pil_kwargs={"quality": 90, "method": 3})
        return "image/webp", buf.getvalue()
    except (KeyError, OSError, ValueError):
        # A Pillow built without WebP: larger, but always there.
        buf = BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=dpi)
        return "image/png", buf.getvalue()

# Atlas reads the explorer may run at once, over every session of the process
# (see ChannelmapGUI._serve_explorer). Each is a few tens of ms and of MB; the
# cap keeps a room full of people exploring from filling the thread pool the
# overlay computes also use, and bounds what they hold in memory together.
_EXPLORER_CONCURRENCY = 3
_explorer_slots_by_loop: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _explorer_slots() -> asyncio.Semaphore:
    """The semaphore sharing :data:`_EXPLORER_CONCURRENCY` on the running loop."""
    loop = asyncio.get_running_loop()
    slots = _explorer_slots_by_loop.get(loop)
    if slots is None:
        slots = _explorer_slots_by_loop[loop] = asyncio.Semaphore(_EXPLORER_CONCURRENCY)
    return slots

_BUTTON_DOWNLOAD = "Download & compute atlas 🧠 ⏳"
_BUTTON_DOWNLOADING = "Downloading atlas… (first use only)"


@dataclass(frozen=True)
class _ExplorerContext:
    """What the open atlas explorer is showing, for what is sent to it next."""

    atlas_name: str
    warp: AtlasWarp | None
    gzip: bool          # whether the browser can gunzip what it is sent
    shape: tuple        # the volume, in voxels, (AP, ML, DV)
    resolution: tuple   # µm per voxel, (AP, ML, DV)


@dataclass(frozen=True)
class _AnatomyRequest:
    """Every input an overlay compute reads, snapshotted on the event loop.

    The compute itself runs in a worker thread, which must not touch widgets:
    Panel/Bokeh models are only safe to read and write under the document lock.
    Capturing everything up front also pins the atlas, so a dropdown change
    mid-compute can't make one render mix two atlases.
    """

    atlas_name: str
    probe_xs: dict
    plot_centers: dict
    y_max: float
    # Where the probe sits: tip, angles and the squish/tilt in force. The one
    # object both the region bands and the locator take their shanks from.
    placement: ProbePlacement
    entry: tuple | None  # None: the trajectory never meets the brain
    bregma_um: tuple | None       # where to draw the landmark dot, if any
    bregma_label: str             # what the locator legend calls that dot
    title_coords: tuple | None    # tip as typed, when that differs from atlas µm
    tip_label: tuple              # tip (AP, ML, DV) as typed, for the legend
    entry_label: tuple | None     # entry (AP, ML, depth along shank) as shown
    generation: int
    # Every electrode's shank, id and probe-local y, to name its region.
    electrode_shanks: tuple = ()
    electrode_ids: tuple = ()
    electrode_ys: tuple = ()
    locator_fig: Any = None  # reused across renders; see _compute_anatomy


@dataclass
class _AnatomyResult:
    """What a worker-thread compute hands back for the loop to draw."""

    bands: list | None = None
    # Region acronym per electrode, keyed like ``survey_values``; electrodes
    # outside the brain are absent.
    region_acronyms: dict | None = None
    error: Exception | None = None
    locator_html: str | None = None
    locator_fig: Any = None


###################################
#### Electrode selection logic ####
###################################


@dataclass
class Electrodes:
    """Manages electrode selection state."""

    wiring_map: Mapping[Electrode, AbstractSet[Electrode]]
    n_maximum_electrodes: int # TODO: implement per-shank maximum for NXTs
    available: set[Electrode] = field(default_factory=set)
    selected: set[Electrode] = field(default_factory=set)
    unavailable: set[Electrode] = field(default_factory=set)
    # Undo/redo stacks store frozen snapshots of `selected`; available and
    # unavailable are re-derived on restore so we never store stale views.
    _undo_stack: list[frozenset[Electrode]] = field(default_factory=list)
    _redo_stack: list[frozenset[Electrode]] = field(default_factory=list)
    _max_history: int = 100

    def __post_init__(self):
        self.available = set(self.wiring_map.keys())

    def select(self, electrode: Electrode):
        if electrode in self.available \
            and len(self.selected) < self.n_maximum_electrodes:
            self.selected.add(electrode)
            self.available.discard(electrode)

            conflicting_electrodes = self.wiring_map[electrode]
            newly_unavailable = conflicting_electrodes & self.available
            self.available -= newly_unavailable
            self.unavailable |= newly_unavailable

    def deselect(self, electrode: Electrode):
        if electrode in self.selected:
            self.selected.discard(electrode)
            self.available.add(electrode)

            nomore_conflicting_electrodes = self.wiring_map[electrode]
            newly_available = nomore_conflicting_electrodes & self.unavailable
            self.available |= newly_available
            self.unavailable -= newly_available

    def clear_selection(self):
        self.available = set(self.wiring_map.keys())
        self.selected = set()
        self.unavailable = set()

    # --- undo / redo --------------------------------------------------

    def push_undo_snapshot(self):
        """Snapshot the current selection so the next mutation is undoable.

        Must be called *before* any mutation that should be one undo step.
        The redo stack is cleared because any new action invalidates the
        previously-undone branch of history.
        """
        self._undo_stack.append(frozenset(self.selected))
        if len(self._undo_stack) > self._max_history:
            del self._undo_stack[0]
        self._redo_stack.clear()

    def can_undo(self) -> bool:
        return bool(self._undo_stack)

    def can_redo(self) -> bool:
        return bool(self._redo_stack)

    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        self._redo_stack.append(frozenset(self.selected))
        self._restore_selection(self._undo_stack.pop())
        return True

    def redo(self) -> bool:
        if not self._redo_stack:
            return False
        self._undo_stack.append(frozenset(self.selected))
        self._restore_selection(self._redo_stack.pop())
        return True

    def _restore_selection(self, target: frozenset[Electrode]):
        """Replace `selected` with `target` and recompute derived sets."""
        self.available = set(self.wiring_map.keys())
        self.selected = set()
        self.unavailable = set()
        for electrode in target:
            if electrode in self.available:
                self.selected.add(electrode)
                self.available.discard(electrode)
                conflicting = self.wiring_map[electrode]
                newly_unavailable = conflicting & self.available
                self.available -= newly_unavailable
                self.unavailable |= newly_unavailable


#################
#### GUI app ####
#################

class ShankOutlineGeometry(NamedTuple):
    """What a probe's outline draws, ready for one renderer per style."""

    x_limits: tuple[float, float]
    outline_xs: list[list[float]]
    outline_ys: list[list[float]]
    bank_lines_xs: list[list[float]]
    bank_lines_ys: list[list[float]]
    shank_labels: tuple[list[float], list[float], list[str]]  # xs, ys, texts
    bank_labels: tuple[list[float], list[float], list[str]]  # xs, ys, texts


def shank_outline_geometry(positions: np.ndarray, single_shank: bool) -> ShankOutlineGeometry:
    """Compute outlines, bank lines and labels from ``(shank, electrode, x, y)`` rows."""
    half_width = 50
    if single_shank:
        centers = [0]
        tip_fraction = 0.1
        x_limits = (-half_width - 150, half_width + 150)
    else:
        centers = [shank_id * 250 for shank_id in range(4)]
        tip_fraction = 0.08
        x_limits = (-half_width - 100, centers[-1] + half_width + 100)

    geometry = ShankOutlineGeometry(x_limits, [], [], [], [], ([], [], []), ([], [], []))
    for shank_id, center in enumerate(centers):
        ys = positions[positions[:, 0] == shank_id, -1]
        max_y, min_y = float(np.max(ys)), float(np.min(ys))
        tip_y = min_y - (max_y - min_y) * tip_fraction
        left, right = center - half_width, center + half_width

        geometry.outline_xs.append([left, right, right, center, left, left])
        geometry.outline_ys.append([max_y + 100, max_y + 100, min_y, tip_y, min_y, max_y + 100])

        if not single_shank:
            geometry.shank_labels[0].append(center)
            geometry.shank_labels[1].append(tip_y - 250)
            geometry.shank_labels[2].append(f"Shank {shank_id}")

        for bank, bank_y in enumerate(ys[::384].tolist()):
            geometry.bank_lines_xs.append([left, right])
            geometry.bank_lines_ys.append([bank_y, bank_y])
            if center == centers[-1]:  # bank labels only beside the rightmost shank
                geometry.bank_labels[0].append(right + 17)
                geometry.bank_labels[1].append(bank_y)
                geometry.bank_labels[2].append(f"Bank {bank}")
    return geometry


class ChannelmapGUI(param.Parameterized):
    """Main GUI class for interactive channelmap generation using Bokeh"""

    # Parameters - will take their value as attributes after class initialization
    default_type = "2.0-4shanks"
    download_button_color = param.String(default="default")
    download_button_label = param.String(default="Select...")

    probe_type = param.Selector(default=default_type,
                                objects=list(WIRING_FILE_MAP.keys()),
                                label="Probe group",
                                doc="Neuropixels hardware group (same sites, readout channels, layout, wiring)")

    probe_subtype = param.Selector(
        default=PROBE_TYPE_MAP[default_type][0],
        objects=PROBE_TYPE_MAP[default_type],
        label="Probe part number",
        doc="IMEC probe part number - affects imro file format. Look at your IMEC order, or plug your probe in SpikeGLX release >= 20260115 and save an imro file to find out its part number.",
    )

    legacy_imro_mode = param.Boolean(
        default=False,
        doc="When True, use legacy integer probe number in IMRO header (SpikeGLX < 20260115 compatibility).",
    )

    reference_id = param.Selector(
        default="External",
        objects=list(REF_ELECTRODES[PROBE_FEATURES[PROBE_TYPE_MAP[default_type][0]]["IMRO_format"]].keys()),
        doc=(
            "Reference to use for recording (probe tip, external pad, or circuit ground (possible for some versions)."
            " Specific channels not implemented."
        ),
    )

    hardware_hp_filter_on = param.Selector(
        default=1,
        objects=[0, 1, None],
        doc=(
            "Whether to turn on Neuropixels 1.0 on-board hardware high-pass filter"
            " (analog equivalent to 1st-order 300Hz hp butterworth)"
        ),
    )

    preset = param.Selector(
        default=SUPPORTED_4shanks_PRESETS[0],
        objects=SUPPORTED_4shanks_PRESETS,
        doc="Channel map common presets",
    )

    shank_selector = param.Selector(
        default=0, objects=[0, 1, 2, 3], doc="Shank of electrodes selected in textbox below"
    )


    def __init__(self, **params):
        super().__init__(**params)

        # Initialize data
        self.wiring_maps_dir = WIRING_MAPS_DIR
        self.wiring_maps = backend.make_wiring_maps(self.wiring_maps_dir)

        # Probe plot geometry
        self.probe_plot_height = 2500
        self.probe_plot_width = 800

        # Probe metadata
        self.ap_gain_default = 500
        self.lf_gain_default = 250

        # Survey overlay state
        self.survey_values: dict[Electrode, float] | None = None
        self.survey_cmap = LinearColorMapper(palette=Viridis256, low=0.0, high=1.0)
        self.survey_color_bar = None
        self.survey_color_bar_title = None
        self._survey_range_suspend = False

        # Region acronym of each electrode, the anatomy's counterpart of
        # ``survey_values``: None until an overlay is computed, and electrodes
        # outside the brain are absent from it.
        self.region_acronyms: dict[Electrode, str] | None = None

        # Anatomy overlay state.  Once an overlay is requested, live-update it
        # whenever any pose / bregma / squish / tilt input changes; set on
        # Compute, not on the first draw, so edits made while that first
        # compute runs reach it too.
        self._anatomy_overlay_active = False
        # Off-loop compute bookkeeping (see _drain_anatomy_requests): whether
        # inputs changed since the last compute started, whether a compute is
        # running, a counter bumped by Clear so a compute that outlives its
        # overlay is dropped, and a flag batched field writes set to hold off
        # recomputes until they're done.
        self._anatomy_dirty = False
        self._anatomy_compute_running = False
        self._anatomy_generation = 0
        self._suppress_anatomy_recompute = False
        # The atlas explorer (see _on_explorer_message): the atlas and warp of
        # the scene it is showing, the latest detail request not yet served,
        # and whether a task is serving them.
        self._explorer_context = None
        # The regions highlighted in the explorer (structure ids of the
        # selected atlas, in order). The list is the browser's; it reports
        # every change, so that a share link can hold it, and is given it
        # back with each scene.
        self._highlighted_region_ids: tuple[int, ...] = ()
        self._explorer_open_request = None
        self._explorer_pending = None
        self._explorer_serving = False
        # Set while code (not the user) writes a coordinate triplet, so the
        # write doesn't re-enter the pose watcher; see _coord_writes.
        self._syncing_coords = False
        # Same dirty/running pair for putting the insertion point on the
        # brain surface (see _drain_entry_settle).
        self._entry_surface_dirty = False
        self._entry_surface_running = False
        # The atlas whose landmark, squish and tilt fields were filled from a
        # share link (see _restore_anatomy_state): an origin located from the
        # atlas later must not write over them. Forgotten on an atlas switch.
        self._restored_reference_atlas = None

        # Load initial data
        self.load_probe_data()

        # Create Bokeh plot
        self.setup_bokeh_plot()

        # Create widgets
        self.create_widgets()

        # Register cleanup on session destroy
        if pn.state.curdoc:
            pn.state.curdoc.on_session_destroyed(self._cleanup_session)

    def _cleanup_session(self, session_context):
        """Clean up resources when session ends"""

        self.clear_bokeh_data()

        if hasattr(self, 'electrode_source'):
            del self.electrode_source
        if hasattr(self, 'tool_state_source'):
            del self.tool_state_source
        if hasattr(self, 'plot'):
            del self.plot
        if hasattr(self, 'plot_pane'):
            del self.plot_pane

        # No gc.collect() here: this runs on the shared event loop for every
        # closed tab, and a full collection froze all sessions for ~6 s in
        # production.  The regular generational GC reclaims the cycles.
        print(f"🧹🧹🧹 Session {session_context.id} cleaned up")


    #####################################
    ##### Probe geometry and wiring #####
    #####################################

    def load_probe_data(self):
        """Load wiring and position data for current probe type"""
        # File mapping
        pos_file, wire_file = WIRING_FILE_MAP[self.probe_type]
        self.positions_file = self.wiring_maps_dir / pos_file
        self.wiring_file = self.wiring_maps_dir / wire_file

        # Probe subtype update
        self.param.probe_subtype.objects = PROBE_TYPE_MAP[self.probe_type]
        if hasattr(self, '_subtype_widget'):
            self._subtype_widget.options = self._build_subtype_options()
        self.probe_subtype = self.param.probe_subtype.objects[0]

        # Load data
        self.positions_df = pd.read_csv(self.positions_file)
        self.wiring_df = pd.read_csv(self.wiring_file)

        # Initialize electrodes
        self.electrodes = Electrodes(self.wiring_maps[self.probe_type], PROBE_FEATURES[self.probe_subtype]["n_readouts_total"])

        # Update preset options based on probe type
        if self.probe_type in ["1.0", "2.0-1shank"]:
            self.param.preset.objects = SUPPORTED_1shank_PRESETS
            # For single shank probes, only shank 0 is available
            self.param.shank_selector.objects = [0]
            self.shank_selector = 0
        elif self.probe_type == "QuadBase":
            self.param.preset.objects = SUPPORTED_QuadBase_PRESETS
            self.param.shank_selector.objects = [0, 1, 2, 3]
            if self.shank_selector not in [0, 1, 2, 3]:
                self.shank_selector = 0
        else:
            self.param.preset.objects = SUPPORTED_4shanks_PRESETS
            # For multi-shank probes, all 4 shanks are available
            self.param.shank_selector.objects = [0, 1, 2, 3]
            if self.shank_selector not in [0, 1, 2, 3]:
                self.shank_selector = 0
        self.preset = self.param.preset.objects[0]


    def create_electrode_data(self):
        """Create the electrode data for Bokeh visualization"""
        positions = self.positions_df.values
        shank_ids, electrode_ids, orig_x, y = positions.T

        # Parameters for visualization
        BAR_WIDTH = 16
        BAR_GAP = 4  # gap between shank outline and survey bar
        shank_width = 100
        half_span = shank_width * 0.7 / 2

        # Map each electrode's x position to the drawn shank's width.
        if self.probe_type == "1.0":
            electrode_width, electrode_height = 15, 14
            x_center_shank = np.zeros(len(positions))
            x = (orig_x - 35) / 24 * half_span
        elif self.probe_type == "2.0-1shank":
            electrode_width, electrode_height = 15, 9
            x_center_shank = np.zeros(len(positions))
            x = (orig_x - 16) / 16 * half_span
        else:  # 4-shanks 2.0 or NXT
            electrode_width, electrode_height = 12, 8
            x_center_shank = shank_ids * 250
            x = x_center_shank + (orig_x - x_center_shank - 16) / 16 * half_span

        # Bars sit just outside the shank outline, mirroring the column the
        # electrode lives in: left-column contacts → bar on the left of the
        # outline, right-column contacts → bar on the right.
        bar_offset = shank_width / 2 + BAR_GAP + BAR_WIDTH / 2
        bar_x = x_center_shank + np.where(x >= x_center_shank, 1, -1) * bar_offset

        # Numeric columns are arrays: Bokeh sends those as binary instead of
        # encoding each of the thousands of values separately.
        electrode_data = {
            "x": x,
            "y": y,
            "width": np.full(len(positions), electrode_width),
            "height": np.full(len(positions), electrode_height),
            "shank_id": shank_ids,
            "electrode_id": electrode_ids,
            "bar_x": bar_x,
            "bar_height": np.full(len(positions), electrode_height * 1.5),
            "region": self._region_column(shank_ids.tolist(), electrode_ids.tolist()),
            **self._electrode_appearance_columns(shank_ids.tolist(), electrode_ids.tolist()),
        }

        # Skip Bokeh's check of every cell, which took half of this method and
        # runs on the event loop for each session: the shape is fixed right here.
        with validate(False):
            self.electrode_source = ColumnDataSource(data=electrode_data)

    def _electrode_appearance_columns(self, shank_ids, electrode_ids) -> dict[str, Any]:
        """Selection- and survey-dependent columns, one value per electrode."""
        n_electrodes = len(shank_ids)
        colors = [""] * n_electrodes
        alphas = np.empty(n_electrodes, dtype=np.float64)
        line_colors = [""] * n_electrodes
        line_widths = np.empty(n_electrodes, dtype=np.int32)
        statuses = [""] * n_electrodes
        vals = np.empty(n_electrodes, dtype=np.float64)
        bar_colors = [""] * n_electrodes
        bar_alphas = np.empty(n_electrodes, dtype=np.float64)

        for i, (shank_id, electrode_id) in enumerate(zip(shank_ids, electrode_ids, strict=True)):
            electrode = Electrode(shank_id, electrode_id)
            statuses[i], colors[i], alphas[i], line_colors[i], line_widths[i] = (
                self.get_electrode_plotting_params(electrode)
            )
            vals[i] = self._get_survey_val(electrode)
            bar_colors[i], bar_alphas[i] = self._get_bar_color_alpha(electrode)

        return {
            "color": colors, "alpha": alphas, "line_color": line_colors, "line_width": line_widths,
            "status": statuses, "val": vals, "bar_color": bar_colors, "bar_alpha": bar_alphas,
        }

    def get_electrode_plotting_params(self, electrode: Electrode):
        """Get electrode fill/border appearance based on selection state."""
        if electrode in self.electrodes.selected:
            return "Selected", "red", 1.0, "darkred", 0
        elif electrode in self.electrodes.unavailable:
            return "Unavailable", "black", 1.0, "darkgray", 0
        else:
            return "Unselected", "lightgray", 0.8, "gray", 0

    def _get_survey_val(self, electrode: Electrode) -> float:
        """Return the survey Val for an electrode, or NaN if none loaded."""
        if self.survey_values is None:
            return float("nan")
        return self.survey_values.get(electrode, float("nan"))

    def _get_region_acronym(self, electrode: Electrode) -> str | None:
        """Region acronym of an electrode, or None: no overlay, or not in the brain."""
        if self.region_acronyms is None:
            return None
        return self.region_acronyms.get(electrode)

    def _region_column(self, shank_ids, electrode_ids) -> list[str]:
        """The ``region`` column of the electrode source: an acronym or "NaN".

        "NaN" as text, to read in the hover tooltip like a missing survey value.
        """
        return [
            self._get_region_acronym(Electrode(shank_id, electrode_id)) or "NaN"
            for shank_id, electrode_id in zip(shank_ids, electrode_ids, strict=True)
        ]

    def _refresh_region_column(self):
        """Push ``region_acronyms`` to the plot (the hover tooltip reads it)."""
        if getattr(self, "electrode_source", None) is None:
            return
        data = self.electrode_source.data
        if "shank_id" not in data:
            return  # the plot is being torn down for another probe type
        self.electrode_source.data["region"] = self._region_column(
            data["shank_id"].tolist(), data["electrode_id"].tolist())

    def _get_survey_color(self, electrode: Electrode) -> str:
        """Map a survey Val to a hex color using the current colormap bounds."""
        val = self._get_survey_val(electrode)
        if not np.isfinite(val):
            return "#dddddd"  # neutral gray for electrodes without survey data
        low = self.survey_cmap.low
        high = self.survey_cmap.high
        if high <= low:
            frac = 0.0
        else:
            frac = (val - low) / (high - low)
        frac = max(0.0, min(1.0, frac))
        # frac can be a NumPy scalar, whose round() is not an int on NumPy < 2.
        idx = int(round(frac * (len(Viridis256) - 1)))  # noqa: RUF046
        return Viridis256[idx]

    def _get_bar_color_alpha(self, electrode: Electrode) -> tuple[str, float]:
        """Return (fill_color, fill_alpha) for the survey sidebar of an electrode."""
        if self.survey_values is None:
            return "#000000", 0.0
        color = self._get_survey_color(electrode)
        alpha = 0.4 if electrode in self.electrodes.unavailable else 1.0
        return color, alpha


    def setup_electrode_visualization(self):
        """Setup the electrode rectangles in Bokeh"""
        # Draw electrodes as rectangles
        self.electrode_renderer = self.plot.rect(
            x="x",
            y="y",
            width="width",
            height="height",
            fill_color="color",
            fill_alpha="alpha",
            line_color="line_color",
            line_width="line_width",
            source=self.electrode_source,
            hover_fill_color="yellow",
            hover_line_color="orange",
            hover_line_width=3,
        )

        # Survey sidebar bars: thin rectangles flanking each electrode contact,
        # colored by survey Val. Invisible (alpha=0) until a survey is loaded.
        self.survey_bar_renderer = self.plot.rect(
            x="bar_x",
            y="y",
            width=16,
            height="bar_height",
            fill_color="bar_color",
            fill_alpha="bar_alpha",
            line_alpha=0,
            source=self.electrode_source,
        )

        # Add shank outlines and labels
        self.add_shank_outlines()


    def add_shank_outlines(self):
        """Add shank outlines and bank labels.

        One renderer per style, not one per shape: each renderer brings about
        ten Bokeh models, which every session then builds, validates,
        serialises and sends on the event loop.
        """
        geometry = shank_outline_geometry(
            self.positions_df.values,
            single_shank=self.probe_type in ["1.0", "2.0-1shank"],
        )
        self.plot.x_range = Range1d(*geometry.x_limits)
        self.plot.multi_line(geometry.outline_xs, geometry.outline_ys, line_width=3, color="black", alpha=1)
        self.plot.multi_line(geometry.bank_lines_xs, geometry.bank_lines_ys, line_width=2, color="gray", alpha=0.7)

        label_xs, label_ys, labels = geometry.shank_labels
        if labels:
            self.plot.text(
                label_xs, label_ys, text=labels,
                text_font_size="12pt", text_color="black", text_align="center",
            )
        label_xs, label_ys, labels = geometry.bank_labels
        self.plot.text(label_xs, label_ys, text=labels, text_font_size="10pt", text_color="gray")

        # Set appropriate axis limits
        self.plot.axis.visible = False
        self.plot.grid.visible = False


    def update_electrode_colors(self):
        """Update electrode colors in the Bokeh plot"""
        data = self.electrode_source.data
        self.electrode_source.data.update(
            self._electrode_appearance_columns(data["shank_id"].tolist(), data["electrode_id"].tolist())
        )


    #####################################
    ##### Electrode selection logic #####
    #####################################

    def on_electrode_selection(self, _, old, new):
        """Handle electrode selection changes (both tap and box select)"""
        if not new:  # No selection
            return

        print(f"Selection changed: {old} -> {new}")

        # One interactive gesture (tap, box drag, zigzag drag) = one undo step.
        self.electrodes.push_undo_snapshot()

        # Single electrode selection - toggle
        if len(new) == 1:
            shank_id = self.electrode_source.data["shank_id"][new[0]]
            electrode_id = self.electrode_source.data["electrode_id"][new[0]]
            electrode = Electrode(shank_id, electrode_id)

            if electrode in self.electrodes.selected:
                self.electrodes.deselect(electrode)
            else:
                self.electrodes.select(electrode)

        # Box selecttion (multiple electrodes)
        elif len(new) > 1:

            if self.select_mode == "deselect":
                print(f"Box deselect: {len(new)} electrodes")
                for idx in new:
                    shank_id = self.electrode_source.data["shank_id"][idx]
                    electrode_id = self.electrode_source.data["electrode_id"][idx]
                    self.electrodes.deselect(Electrode(shank_id, electrode_id))


            elif self.select_mode == "select":
                print(f"Box select: {len(new)} electrodes")
                for idx in new:
                    shank_id = self.electrode_source.data["shank_id"][idx]
                    electrode_id = self.electrode_source.data["electrode_id"][idx]
                    self.electrodes.select(Electrode(shank_id, electrode_id))

            elif self.select_mode == "zigzag_select":
                # zigzag logic - even electrodes in 1.0, 0, 3, 4, 7, 8... if 2.0
                print(f"Box zigzag select: {len(new)} electrodes")
                zigzag_subset = self.get_zigzag_subset()
                for idx in new:
                    shank_id = self.electrode_source.data["shank_id"][idx]
                    electrode_id = self.electrode_source.data["electrode_id"][idx]
                    if electrode_id in zigzag_subset:
                        self.electrodes.select(Electrode(shank_id, electrode_id))

            elif self.select_mode == "interleaved_select":
                # interleaved logic - rows 0,1 then skip 2,3, then rows 4,5... (0,1,4,5,8,9...)
                print(f"Box interleaved select: {len(new)} electrodes")
                interleaved_subset = self.get_interleaved_subset()
                for idx in new:
                    shank_id = self.electrode_source.data["shank_id"][idx]
                    electrode_id = self.electrode_source.data["electrode_id"][idx]
                    if electrode_id in interleaved_subset:
                        self.electrodes.select(Electrode(shank_id, electrode_id))

            elif self.select_mode == "dependent_deselect":
                self._deselect_dependents(new)

            elif self.select_mode == "zigzag_dependent_deselect":
                self._deselect_dependents(new, subset=self.get_zigzag_subset())

        # Update electrode visualization
        self.update_electrode_colors()
        self.update_electrode_counter()
        self.refresh_undo_buttons()

        # Clear the selection to allow for new interactions.
        #
        # No gc.collect() here: a full collection walks every live object in
        # the process, and on the production server (GBs of RSS, hundreds of
        # thousands of Bokeh models across sessions) that froze the single
        # event loop for 20-90 s per click -- failing healthchecks and getting
        # users' websockets dropped by the proxy.
        self.electrode_source.selected.indices = []


    def _deselect_dependents(self, indices, subset=None):
        """Free blocked sites in the box, optionally restricted to electrode IDs.

        Collect blockers before mutating selection. Selected sites in the box
        are not targets, and this operation never selects the freed sites.
        The caller owns the gesture's undo snapshot and visualization refresh.
        """
        subset = None if subset is None else set(subset)
        unavailable_in_span = set()
        for idx in indices:
            shank_id = self.electrode_source.data["shank_id"][idx]
            electrode_id = self.electrode_source.data["electrode_id"][idx]
            if subset is not None and electrode_id not in subset:
                continue
            electrode = Electrode(shank_id, electrode_id)
            if electrode in self.electrodes.unavailable:
                unavailable_in_span.add(electrode)

        to_deselect = set()
        for u in unavailable_in_span:
            for s in self.electrodes.selected:
                if u in self.electrodes.wiring_map[s]:
                    to_deselect.add(s)

        for s in to_deselect:
            self.electrodes.deselect(s)

    def get_zigzag_subset(self):
        N_per_shank = PROBE_FEATURES[self.probe_subtype]["n_sites_per_shank"]
        if self.probe_type == "1.0":
            zigzag_subset = np.arange(0, N_per_shank, 2)
        else:
            zigzag_subset = []
            i = 0
            while i < N_per_shank:  # Limit to 192 channels for bank 0
                zigzag_subset.append(i)
                zigzag_subset.append(i + 3)
                i += 4
            zigzag_subset = np.array(zigzag_subset)
        return zigzag_subset

    def get_interleaved_subset(self):
        """Return electrode IDs for the interleaved pattern: pairs 0-1, skip 2-3, pairs 4-5, ...
        Selects every other row (two adjacent electrodes per row), e.g. 0,1,4,5,8,9,..."""
        N_per_shank = PROBE_FEATURES[self.probe_subtype]["n_sites_per_shank"]
        if self.probe_type == "1.0":
            # 1.0 has one electrode per row; select every other pair of rows
            interleaved_subset = []
            i = 0
            while i < N_per_shank:
                interleaved_subset.append(i)
                interleaved_subset.append(i + 1)
                i += 4
            interleaved_subset = np.array(interleaved_subset)
        else:
            # 2.0 probes: 2 electrodes per row, groups of 4 = 2 rows.
            # Select first row of each pair of rows (electrodes 0,1 then 4,5 then 8,9...)
            interleaved_subset = []
            i = 0
            while i < N_per_shank:
                interleaved_subset.append(i)
                interleaved_subset.append(i + 1)
                i += 4
            interleaved_subset = np.array(interleaved_subset)
        return interleaved_subset


    def apply_preset(self):
        """Apply selected preset configuration"""
        if self.preset:
            self.electrodes.push_undo_snapshot()
            self.electrodes.clear_selection()
            preset_electrodes = backend.get_preset_candidates(self.preset, self.probe_type, self.wiring_df)
            for shank_id, electrode_id in preset_electrodes:
                self.electrodes.select(Electrode(shank_id, electrode_id))

            # Update visualization
            self.update_electrode_colors()
            self.update_electrode_counter()
            self.refresh_undo_buttons()


    def parse_electrode_input(self, text):
        """Parse electrode input string like '1,2,3,5,7' or '1-5,7'"""
        if not text.strip():
            return []

        electrodes = []
        # Use the selected shank from the shank selector
        shank_id = self.shank_selector

        # Split by commas and process each part
        parts = text.split(",")
        for part in parts:
            part = part.strip()
            if not part:
                continue

            # Check for range notation (e.g., '1-5' or '1..5')
            range_match = re.match(r"(\d+)[-.]\.?(\d+)", part)
            if range_match:
                start, end = map(int, range_match.groups())
                for e_id in range(start, end + 1):
                    electrodes.append((shank_id, e_id))
            else:
                # Single electrode
                try:
                    e_id = int(part)
                    electrodes.append((shank_id, e_id))
                except ValueError:
                    continue

        return electrodes


    def apply_electrode_input(self):
        """Add electrodes from text input to current selection (same logic as box selection)"""
        try:
            text = self.electrode_input.value
            electrodes = self.parse_electrode_input(text)
            if not electrodes:
                return

            self.electrodes.push_undo_snapshot()
            for (shank_id, electrode_id) in electrodes:
                self.electrodes.select(Electrode(shank_id, electrode_id))

            # Update visualization
            self.update_electrode_colors()
            self.update_electrode_counter()
            self.refresh_undo_buttons()

        except Exception as e:  # noqa: BLE001 - bad user input must not crash the session
            print(f"Error parsing electrode input: {e}")


    def clear_selection(self):
        """Clear all selected electrodes"""
        if self.electrodes.selected:
            self.electrodes.push_undo_snapshot()
        self.electrodes.clear_selection()

        # Update visualization
        self.update_electrode_colors()
        self.update_electrode_counter()
        self.refresh_undo_buttons()


    ###############################
    ##### IMRO and PDF output #####
    ###############################

    def ready_to_download(self):
        # Check number of selected electrodes
        if not any(self.electrodes.selected):
            print("No electrodes selected")
            return False
        n_selected = len(self.electrodes.selected)
        max_allowed = self.electrodes.n_maximum_electrodes
        if n_selected < max_allowed:
            print(f"IMRO file NOT generated - you still have {max_allowed - n_selected} electrodes to select!")
            return False
        return True

    def update_filename(self, reset=False):
        if reset:
            self.filename_input.value = f"manual_selection_{self.probe_type}"
        stem = self.filename_input.value
        for extension in (".imro", ".pdf", ".json", ".csv"):
            stem = stem.replace(extension, "")
        self.filename_input.value = stem
        self.download_imro_button.filename = f"{stem}.imro"
        self.download_pdf_button.filename = f"{stem}.pdf"
        self.download_kilosort_button.filename = f"{stem}.json"
        self.download_table_button.filename = f"{stem}.csv"

    def generate_imro(self):
        """Generate IMRO file from current selection"""

        # Convert selection to array format
        selected_array = np.array([[e.shank_id, e.electrode_id] for e in  self.electrodes.selected])

        # Generate IMRO list (always use string part number for feature lookup)
        self.imro_list = imro.generate_imro_channelmap(
            probe_type=self.probe_type,
            custom_electrodes=selected_array,
            wiring_file=self.wiring_file,
            layout_preset=None,
            reference_id=self.reference_id,
            probe_subtype=self.probe_subtype,
            ap_gain=self.ap_gain_input.value,
            lf_gain=self.lf_gain_input.value,
            hp_filter=self.hardware_hp_filter_on,
        )

        # In legacy mode, replace the part-number header with the legacy integer
        if self.legacy_imro_mode and self.probe_subtype in PROBE_FEATURES:
            legacy_id = PROBE_FEATURES[self.probe_subtype]["SpikeGLX_probe_type"]
            self.imro_list[0] = (legacy_id, self.imro_list[0][1])

    def generate_imro_content(self):
        if not self.ready_to_download():
            return

        # Update filename and generate IMRO list
        self.update_filename()
        self.generate_imro()

        # Convert list to string
        content_lines = []
        header = self.imro_list[0]
        content_lines.append(f"({header[0]},{header[1]})")

        for entry in self.imro_list[1:]:
            entry_str = " ".join(str(x) for x in entry)
            content_lines.append(f"({entry_str})")

        content = "".join(content_lines)
        return StringIO(content)

    def generate_pdf_content(self):
        if not self.ready_to_download():
            return

        # Update filename and generate IMRO list
        self.update_filename()
        self.generate_imro()

        # Collect anatomy overlay data (if active)
        anatomy_bands = None
        if self._anatomy_overlay_active:
            band_src = self.region_band_source.data
            if band_src["x"]:
                plot_centers = self._shank_plot_centers()
                center_to_shank = {round(v, 3): k for k, v in plot_centers.items()}
                anatomy_bands = []
                for i in range(len(band_src["x"])):
                    shank_id = center_to_shank.get(round(band_src["x"][i], 3), 0)
                    y_mid = band_src["y"][i]
                    height = band_src["height"][i]
                    anatomy_bands.append({
                        "shank_id": shank_id,
                        "y_min": y_mid - height / 2,
                        "y_max": y_mid + height / 2,
                        "color": band_src["color"][i],
                        "acronym": band_src["acronym"][i],
                    })

        # Collect survey overlay data (if loaded)
        survey_colors = None
        survey_range = None
        if self.survey_values is not None:
            survey_colors = {
                (e.shank_id, e.electrode_id): self._get_survey_color(e)
                for e in self.survey_values
            }
            survey_range = (self.survey_cmap.low, self.survey_cmap.high)

        # Create memory buffer
        buffer = BytesIO()

        try:
            # Make figure
            title = self.filename_input.value
            backend.plot_probe_layout(
                self.probe_type,
                self.imro_list,
                self.positions_file,
                self.wiring_file,
                title,
                figsize=(2, 30),
                save_plot=False,
                anatomy_bands=anatomy_bands,
                survey_colors=survey_colors,
                survey_range=survey_range,
            )

            # Save current figure to buffer
            plt.savefig(buffer, format="pdf", dpi=300, bbox_inches="tight")
            buffer.seek(0)

        finally:
            # No gc.collect() here: a full collection walks every live object
            # in the process and froze the shared event loop (and every other
            # session) for seconds per download.  Closing the figure drops
            # pyplot's reference; the regular generational GC frees the rest.
            plt.close('all')

        return buffer

    def generate_kilosort_channelmap(self):
        if not self.ready_to_download():
            return

        # Update filename and generate IMRO list
        self.update_filename()
        self.generate_imro()

        # Generate Kilosort channelmap dictionary
        kilosort_dict = backend.generate_kilosort_channelmap_dict(
            self.imro_list,
            self.positions_file
        )

        # Convert numpy arrays to lists for JSON serialization
        kilosort_dict_serializable = {
            'chanMap': kilosort_dict['chanMap'].tolist(),
            'xc': kilosort_dict['xc'].tolist(),
            'yc': kilosort_dict['yc'].tolist(),
            'kcoords': kilosort_dict['kcoords'].tolist(),
            'n_chan': int(kilosort_dict['n_chan'])
        }

        # Convert to JSON string and return as StringIO
        json_str = json.dumps(kilosort_dict_serializable, indent=2)
        return StringIO(json_str)

    # Text written to the table for a value that does not exist: no survey
    # loaded, no anatomical overlay computed, or an electrode outside the brain.
    _TABLE_MISSING = "NaN"

    def electrodes_table(self) -> pd.DataFrame:
        """Every electrode of the probe with all its fields, one row each.

        The fields the hover tooltip shows, for the whole probe at once:
        where the electrode is and how it is wired
        (:func:`pixelmap.backend.electrode_table`), then its selection
        ``status``, its ``survey_value`` and its ``region_acronym``. The last
        two are missing (NaN / None) until a survey is loaded and an
        anatomical overlay computed.
        """
        table = backend.electrode_table(self.positions_df, self.wiring_df)
        electrodes = [
            Electrode(shank_id, electrode_id)
            for shank_id, electrode_id in zip(table["shank"].tolist(), table["electrode"].tolist())
        ]
        table["status"] = [self.get_electrode_plotting_params(e)[0] for e in electrodes]
        table["survey_value"] = [self._get_survey_val(e) for e in electrodes]
        table["region_acronym"] = [self._get_region_acronym(e) for e in electrodes]
        return table

    def generate_table_content(self):
        """The *Table* download: :meth:`electrodes_table` as CSV.

        Unlike the IMRO, PDF and Kilosort files it describes the probe as it
        is right now, so it does not wait for the selection to be complete.
        """
        self.update_filename()
        return StringIO(self.electrodes_table().to_csv(index=False, na_rep=self._TABLE_MISSING))

    def apply_uploaded_imro(self):

        if self.imro_file_loader.value is None:
            _notify("warning", "No .imro file found - upload one before clicking this button.",
                    duration=10_000)
            return

        file_extension = str(self.imro_file_loader.filename).split(".")[-1]
        if file_extension != "imro":
            _notify("error", f"You must upload an .imro file, not .{file_extension}!",
                    duration=10_000)
            return

        imro_file_content = self.imro_file_loader.value
        if isinstance(imro_file_content, bytes):
            imro_file_content = imro_file_content.decode("utf-8")
        imro_list = imro.parse_imro_file(imro_file_content.strip())

        try:
            (imro_electrodes,
            parsed_probe_type,
            parsed_probe_subtype,
            parsed_reference_id,
            parsed_ap_gain,
            parsed_lf_gain,
            parsed_hp_filter,
            ) = imro.parse_imro_list(imro_list)
        except:
            _notify("error", "Failed to parse uploaded imro file.")
            return

        # Setting probe_type triggers load_probe_data, which updates probe_subtype.objects
        self.probe_type = parsed_probe_type

        # Map probe_subtype: part-number string → direct; legacy int → nearest matching part number
        if parsed_probe_subtype in self.param.probe_subtype.objects:
            self.probe_subtype = parsed_probe_subtype
        elif isinstance(parsed_probe_subtype, int) and parsed_probe_subtype in LEGACY_INT_TO_IMRO_FORMAT:
            imro_fmt = LEGACY_INT_TO_IMRO_FORMAT[parsed_probe_subtype]
            for pn in self.param.probe_subtype.objects:
                if PROBE_FEATURES[pn]["IMRO_format"] == imro_fmt:
                    self.probe_subtype = pn
                    break

        self.reference_id = parsed_reference_id
        if parsed_ap_gain is not None:
            self.ap_gain_input.value = parsed_ap_gain
        if parsed_lf_gain is not None:
            self.lf_gain_input.value = parsed_lf_gain
        if parsed_hp_filter is not None:
            self.hardware_hp_filter_on = parsed_hp_filter

        self.electrodes.push_undo_snapshot()
        self.electrodes.clear_selection()
        for shank_id, electrode_id in imro_electrodes:
            self.electrodes.select(Electrode(shank_id, electrode_id))

        self.update_electrode_colors()
        self.update_electrode_counter()
        self.refresh_undo_buttons()

    ###################################
    ##### Anatomical overlay logic ####
    ###################################

    def setup_region_bands(self):
        """Initialize the empty Bokeh sources + glyphs for the anatomy overlay.

        Three layers, drawn back-to-front so labels stay on top of bands:
          - colored band rectangles (fill behind the shank),
          - boundary tick marks (horizontal lines at region transitions),
          - region acronym text labels next to each band.
        """
        self.region_band_source = ColumnDataSource(
            data={"x": [], "y": [], "width": [], "height": [], "color": [], "acronym": []}
        )
        self.region_band_renderer = self.plot.rect(
            x="x", y="y", width="width", height="height",
            fill_color="color", fill_alpha=0.25, line_color=None,
            source=self.region_band_source,
        )

        self.region_boundary_source = ColumnDataSource(
            data={"x0": [], "x1": [], "y0": [], "y1": []}
        )
        self.region_boundary_renderer = self.plot.segment(
            x0="x0", y0="y0", x1="x1", y1="y1",
            line_color="#444444", line_width=1, line_dash="dashed",
            source=self.region_boundary_source,
        )

        self.region_label_source = ColumnDataSource(
            data={"x": [], "y": [], "text": [], "color": [], "center": []}
        )
        self.region_label_renderer = self.plot.text(
            x="x", y="y", text="text", text_color="color",
            text_font_size="10pt", text_baseline="middle", text_align="left",
            source=self.region_label_source,
        )

    def _available_atlases(self) -> tuple[list[str], str]:
        """List atlases known to brainglobe; fall back to a single default."""
        default = "allen_mouse_25um"
        try:
            atlases = anatomy_atlas.list_atlases()
        except Exception:  # noqa: BLE001 - registry unavailable: offer the default atlas
            return [default], default
        if not atlases:
            return [default], default
        if default not in atlases:
            atlases = [default] + list(atlases)
        return list(atlases), default

    def _shank_probe_xs(self) -> dict[int, float]:
        """Probe-local x (µm) at the *median* of each shank's electrodes."""
        return {
            int(s): float(self.positions_df[self.positions_df["shank"] == s]["x"].median())
            for s in sorted(self.positions_df["shank"].unique())
        }

    def _shank_plot_centers(self) -> dict[int, float]:
        """Bokeh-plot x at the center of each shank's drawn outline."""
        if self.probe_type in ["1.0", "2.0-1shank"]:
            return {0: 0.0}
        return {sid: sid * 250.0 for sid in self._shank_probe_xs()}

    def _shank_plot_width(self) -> float:
        """Width (in plot units) to draw region bands at, narrower than the shank."""
        return 90.0  # shank outlines are 100 wide

    def _region_label_offset(self, half_width: float) -> float:
        """Horizontal offset for region acronym labels. Pushed out to clear the
        survey sidebar bars (outer edge ~half_width + 25) when a survey overlay
        is loaded; snug to the bands otherwise."""
        if self.survey_values is not None:
            return half_width + 33
        return half_width + 14

    def _reposition_region_labels(self):
        """Re-place anatomy region labels for the current survey state. Idempotent;
        a no-op when no anatomy overlay is shown."""
        data = self.region_label_source.data
        centers = data.get("center")
        if not centers:
            return
        offset = self._region_label_offset(self._shank_plot_width() / 2)
        new = dict(data)
        new["x"] = [c + offset for c in centers]
        self.region_label_source.data = new

    @pn.io.with_lock
    async def _on_compute_anatomy_click(self, event):
        """Compute button: (re)draw the overlay off the event loop.

        See :meth:`_drain_anatomy_requests` for why the work runs in a thread.

        ``with_lock`` is not optional.  Panel schedules async callbacks with
        ``nolock`` set unless the function carries ``lock = True``
        (``panel.io.server.async_execute``), and the drawing writes to Bokeh
        ``ColumnDataSource`` models directly.  Without the document lock every
        such write raises "_pending_writes should be non-None ...", which
        Bokeh turns into a *silently* dead overlay: the exception surfaces in
        the server log, the plot never updates, and the button is left stuck
        on its "Downloading…" label.  Panel's own widgets survive unlocked
        callbacks; raw Bokeh models do not.

        Bokeh holds the lock across the ``await`` rather than around each
        statement (``ServerSession._needs_document_lock``), so this stays a
        per-session lock: the event loop is free to serve other users while
        the work runs, and the session cannot be reaped mid-compute.
        """
        self._set_anatomy_overlay_active(True)
        self._anatomy_dirty = True
        await self._drain_anatomy_requests()

    def _request_anatomy_recompute(self):
        """Schedule an off-loop overlay recompute from a synchronous callback.

        Coalesces: while a compute is in flight the new drain returns at once,
        and the running one picks up the latest inputs when it finishes, so a
        burst of edits costs one extra compute, not one each.
        """
        self._anatomy_dirty = True
        pn.state.execute(self._drain_anatomy_requests)

    @pn.io.with_lock
    async def _drain_anatomy_requests(self):
        """Run overlay computes in a worker thread until the inputs stop changing.

        On the server, GUI callbacks run on the Bokeh event loop that serves
        every session and the healthcheck, and every part of an overlay is slow
        there: a cold atlas takes seconds to download, a cached one 0.7–3.3 s
        to slice and render (allen_mouse_25um → 10um), and an AC origin up to
        ~8 s to locate.  So all of that happens in worker threads, and only the
        snapshot and the drawing touch the loop.

        One drain per session at a time (``_anatomy_compute_running``); a
        request arriving mid-compute sets ``_anatomy_dirty`` and is served by
        the next lap.  Each lap snapshots the widgets only after its downloads
        and origin lookup, so it always draws the *current* pose and atlas —
        including an atlas picked while the previous one was still downloading.
        """
        if self._anatomy_compute_running:
            return
        self._anatomy_compute_running = True
        try:
            while self._anatomy_dirty and self._anatomy_overlay_active:
                self._anatomy_dirty = False
                name = self._selected_atlas_name()
                if not anatomy_atlas.is_downloaded(name):
                    self.compute_anatomy_button.name = _BUTTON_DOWNLOADING
                    self.compute_anatomy_button.disabled = True
                    try:
                        await asyncio.to_thread(anatomy_atlas.ensure_downloaded, name)
                    except Exception as exc:  # noqa: BLE001 - any download failure is reported to the user
                        print(f"Atlas download failed: {exc}")
                        # Whatever is on screen is for another atlas now, and
                        # leaving the overlay live would retry the download on
                        # every later edit.  Clicking Compute retries.
                        self.clear_anatomy_overlay()
                        self._refresh_compute_button()
                        if isinstance(exc, ExtraAtlasError):
                            # An atlas that ships with PixelMap: there is
                            # no connection to check. The error says what
                            # is wrong with the installation.
                            _notify("error", str(exc), duration=15_000)
                        else:
                            _notify(
                                "error",
                                f"Could not download '{name}'. Check your connection and retry.",
                            )
                        return
                if self._origin_spec(name)["status"] == "ac_pending":
                    # Before the snapshot, so this lap draws with the origin.
                    await self._locate_ac_origin(name)
                # The insertion point follows the brain surface, which needs
                # the atlas; settle it before the snapshot so this lap draws
                # the probe (and its entry point) where they really are.
                await self._settle_entry()
                if self._anatomy_dirty:
                    continue  # inputs moved while we waited: re-snapshot
                request = self._anatomy_request()
                # The explorer, if open, draws the probe itself and only needs
                # telling where it now is: no reason to make it wait for the
                # bands and the figure.
                self._send_explorer_pose()
                result = await asyncio.to_thread(self._compute_anatomy, request)
                self._apply_anatomy(request, result)
        finally:
            self._anatomy_compute_running = False
            self.compute_anatomy_button.disabled = False

    def compute_anatomy_overlay(self):
        """Compute and draw the overlay for the current pose (the Compute button).

        Runs the same off-loop drain as the GUI.  With no event loop running
        (scripts, tests) Panel runs it to completion before returning; inside a
        running loop (the served app, Jupyter) it is scheduled instead.
        """
        self._set_anatomy_overlay_active(True)
        self._request_anatomy_recompute()

    def _set_anatomy_overlay_active(self, active: bool):
        """Turn the live overlay on or off, and the controls that only matter with it.

        Without an overlay the panel is collapsed to the atlas dropdown and
        the Compute button: the probe-placement fields, region search
        included, would be positioning a probe nothing is drawn for.
        """
        self._anatomy_overlay_active = active
        for attr in ("anatomy_pose_section", "clear_anatomy_button"):
            if hasattr(self, attr):
                getattr(self, attr).visible = active

    def _entry_label(self) -> tuple | None:
        """Insertion point for the locator legend: Entry AP, ML and the depth."""
        values = (self.entry_ap_input.value, self.entry_ml_input.value,
                  self.tip_depth_input.value)
        return None if any(v is None for v in values) else tuple(float(v) for v in values)

    def _anatomy_request(self) -> _AnatomyRequest:
        """Snapshot the overlay's inputs.  Event loop only; cheap, no atlas reads."""
        atlas_name = self._selected_atlas_name()
        # Bregma dot whenever an estimate exists or we're in bregma mode (using
        # the current, possibly-edited, values). The squish/tilt warp applies
        # in either coordinate mode.
        bregma_mode = bool(self.bregma_relative_toggle.value)
        spec = self._origin_spec(atlas_name)
        status = spec["status"]
        bregma_um = None
        if bregma_mode or status in ("defined", "estimate"):
            bregma_um = self._bregma_origin_um()
        # An atlas drawn in the stereotaxic frame defines its bregma; every
        # other dot is somebody's estimate, and the legend says so.
        defined_bregma = status == "defined" and spec["landmark"] == "bregma"
        return _AnatomyRequest(
            atlas_name=atlas_name,
            probe_xs=self._shank_probe_xs(),
            plot_centers=self._shank_plot_centers(),
            y_max=float(self.positions_df["y"].max()),
            placement=self._probe_placement(),  # as the insertion point used
            entry=self._entry_atlas_um(),  # settled by the drain just before
            bregma_um=bregma_um,
            bregma_label="bregma" if defined_bregma else "bregma (est.)",
            # The locator titles quote the tip; in bregma mode they must quote
            # it the way the fields do, not in atlas µm.
            title_coords=(tuple(_fval(w) for w in self._tip_inputs)
                          if bregma_mode else None),
            tip_label=tuple(_fval(w) for w in self._tip_inputs),
            entry_label=self._entry_label(),
            generation=self._anatomy_generation,
            electrode_shanks=tuple(self.positions_df["shank"].tolist()),
            electrode_ids=tuple(self.positions_df["electrode"].tolist()),
            electrode_ys=tuple(self.positions_df["y"].tolist()),
            locator_fig=self._locator_fig,
        )

    def _compute_anatomy(self, req: _AnatomyRequest) -> _AnatomyResult:
        """Every atlas read an overlay needs.  Runs in a worker thread.

        Must not touch widgets, Bokeh models or session state — only ``req``
        and the atlas.

        The bands on the shanks and the probe in the locator are two views of
        one thing, so both are handed the same ``req.placement``: the regions
        reported along a shank are those under the shank the locator draws.
        """
        try:
            bands = compute_region_bands(
                shank_positions=req.probe_xs,
                y_range=(0.0, req.y_max),
                placement=req.placement,
                atlas_name=req.atlas_name,
                step_um=25.0,
            )
        except Exception as exc:  # noqa: BLE001 - any lookup failure is reported to the user
            return _AnatomyResult(error=exc)

        # Each electrode's region is the band behind it: read off the bands,
        # not looked up again, so the two cannot disagree.
        acronyms = band_acronyms_at(bands, req.electrode_shanks, req.electrode_ys)
        region_acronyms = {
            Electrode(shank_id, electrode_id): acronym
            for shank_id, electrode_id, acronym in zip(
                req.electrode_shanks, req.electrode_ids, acronyms, strict=True)
            if acronym is not None
        }
        result = _AnatomyResult(
            bands=bands, region_acronyms=region_acronyms, locator_fig=req.locator_fig)
        try:
            # Reuse this session's figure: building one per render cost 3.1 MB
            # of RSS per overlay compute, and the overlay recomputes on every
            # pose edit.
            with self._locator_lock:
                fig = render_locator(
                    req.atlas_name,
                    placement=req.placement,
                    shank_positions=req.probe_xs,
                    y_range=(0.0, req.y_max),
                    bregma_um=req.bregma_um,
                    bregma_label=req.bregma_label,
                    entry_um=req.entry,
                    title_coords=req.title_coords,
                    tip_label_um=req.tip_label,
                    entry_label_um=req.entry_label,
                    fig=req.locator_fig,
                )
                result.locator_fig = fig
                result.locator_html = self._fig_to_locator_html(fig)
        except Exception as exc:  # noqa: BLE001 - a failed locator shouldn't sink the overlay
            print(f"Locator render failed: {exc}")
        # Hand back the chunk buffers this render churned through.  They are
        # already freed; this is what unmaps them, so repeated overlay computes
        # don't ratchet RSS upward for the life of the process.
        anatomy_atlas.reclaim_free_memory()
        return result

    def _apply_anatomy(self, req: _AnatomyRequest, result: _AnatomyResult):
        """Draw a finished compute.  Event loop only (writes Bokeh models)."""
        if req.generation != self._anatomy_generation:
            # Cleared while computing: drop the stale result.
            if result.locator_fig is not self._locator_fig:
                plt.close(result.locator_fig)
            return
        self._locator_fig = result.locator_fig
        self._refresh_compute_button()
        if result.error is not None:
            print(f"Anatomy lookup failed: {result.error}")
            return

        bands = result.bands
        width = self._shank_plot_width()
        half_width = width / 2
        # Pull label text outside the shank outline so it doesn't overlap the
        # electrode rects; the offset widens when a survey overlay is loaded so
        # labels clear the survey sidebar bars.
        label_offset = self._region_label_offset(half_width)
        plot_centers = req.plot_centers

        band_data = {"x": [], "y": [], "width": [], "height": [], "color": [], "acronym": []}
        label_data = {"x": [], "y": [], "text": [], "color": [], "center": []}
        boundary_data = {"x0": [], "x1": [], "y0": [], "y1": []}
        # Track which boundaries we've already drawn per shank so adjacent
        # bands sharing a transition don't double up on the line.
        seen_boundaries: set[tuple[int, float]] = set()

        for band in bands:
            plot_center = plot_centers.get(band.shank_id)
            if plot_center is None:
                continue
            y_mid = (band.y_min + band.y_max) / 2
            color_hex = "#{:02x}{:02x}{:02x}".format(*band.rgb)

            band_data["x"].append(plot_center)
            band_data["y"].append(y_mid)
            band_data["width"].append(width)
            band_data["height"].append(band.y_max - band.y_min)
            band_data["color"].append(color_hex)
            band_data["acronym"].append(band.acronym)

            label_data["x"].append(plot_center + label_offset)
            label_data["center"].append(plot_center)
            label_data["y"].append(y_mid)
            label_data["text"].append(band.acronym)
            # Slightly darker than the swatch so labels stay readable on white.
            label_data["color"].append(_darken_hex(color_hex, factor=0.6))

            for boundary_y in (band.y_min, band.y_max):
                key = (band.shank_id, round(boundary_y, 3))
                if key in seen_boundaries:
                    continue
                seen_boundaries.add(key)
                boundary_data["x0"].append(plot_center - half_width)
                boundary_data["x1"].append(plot_center + half_width)
                boundary_data["y0"].append(boundary_y)
                boundary_data["y1"].append(boundary_y)

        self.region_band_source.data = band_data
        self.region_label_source.data = label_data
        self.region_boundary_source.data = boundary_data
        self.region_acronyms = result.region_acronyms
        self._refresh_region_column()

        self._update_anatomy_legend(bands)
        # The atlas is now downloaded, so the origin corner can be shown.
        self._update_anatomy_origin_note()
        if result.locator_html is not None:
            self.anatomy_locator.object = result.locator_html

        self.anatomy_locator_section.visible = True

    def clear_anatomy_overlay(self):
        """Wipe the region bands, labels, boundaries and reset the legend."""
        self._set_anatomy_overlay_active(False)  # stop live-updating, collapse the panel
        # Any compute still in flight finishes in its worker thread, but its
        # result is for an overlay the user just dismissed: drop it.
        self._anatomy_generation += 1
        self.region_band_source.data = {
            "x": [], "y": [], "width": [], "height": [], "color": [], "acronym": [],
        }
        self.region_label_source.data = {"x": [], "y": [], "text": [], "color": [], "center": []}
        self.region_boundary_source.data = {"x0": [], "x1": [], "y0": [], "y1": []}
        if self.region_acronyms is not None:
            self.region_acronyms = None
            self._refresh_region_column()
        self.anatomy_legend.object = self._empty_legend_html()
        self.anatomy_locator.object = ""
        self.anatomy_locator_section.visible = False
        if self._locator_fig is not None:
            plt.close(self._locator_fig)
            self._locator_fig = None

        # Hand back the atlas's RAM: nothing on screen needs it any more, and an
        # annotation volume is 308 MB for allen_mouse_25um and up to 4.8 GB for
        # a 10 µm atlas.  Recomputing reloads it from the local on-disk cache in
        # ~130 ms, which is a fair price for not sitting on gigabytes.
        #
        # Off-thread on purpose: the release takes the atlas lock, which a
        # concurrent download can hold for seconds, and this method runs on the
        # Bokeh event loop that serves every other session.  Fire-and-forget —
        # if it loses a race with someone else loading an atlas, that atlas is
        # simply the resident one and the memory is reclaimed on the next switch.
        threading.Thread(
            target=anatomy_atlas.release_atlas_memory,
            name="pixelmap-atlas-release",
            daemon=True,
        ).start()

    def _fig_to_locator_html(self, fig) -> str:
        """Convert a matplotlib figure to an HTML img with click-to-lightbox."""
        # The side panel's image. Clicking it shows it enlarged at once, and
        # asks for the large one (see _LOCATOR_ZOOM_DPI): the event below is
        # heard by the atlas explorer's component, which is this session's
        # channel to the server (pixelmap/gui/atlas_explorer.js).
        mime, data = _figure_image(fig, _LOCATOR_PANEL_DPI)
        src = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
        return (
            '<div style="cursor:zoom-in;"'
            ' onclick="(function(el){'
            'var src=el.querySelector(\'img\').src;'
            'var lb=document.createElement(\'div\');'
            'lb.style.cssText=\'position:fixed;top:0;left:0;width:100vw;height:100vh;'
            'background:rgba(0,0,0,0.85);z-index:9999;display:flex;'
            'align-items:center;justify-content:center;cursor:zoom-out;\';'
            'var img=document.createElement(\'img\');'
            'img.src=src;'
            # Fills the window (the image is larger than most screens), keeping
            # its proportions; the white backdrop is the figure's own.
            'img.style.cssText=\'width:97vw;height:96vh;object-fit:contain;'
            'background:#fff;border-radius:8px;box-shadow:0 0 40px rgba(0,0,0,0.5);\';'
            'lb.appendChild(img);'
            'window.dispatchEvent(new CustomEvent(\'pixelmap:locator-zoom\','
            '{detail:{img:img}}));'
            'lb.addEventListener(\'click\',function(){document.body.removeChild(lb);});'
            'document.body.appendChild(lb);'
            '})(this)">'
            f'<img src="{src}" style="width:320px;display:block;">'
            '</div>'
        )

    #################################
    ##### Advanced atlas explorer ####
    #################################
    #
    # The explorer is drawn by the browser (pixelmap/gui/atlas_explorer.js).
    # The server answers two messages in a worker thread: "open", with
    # everything the browser needs to explore on its own, and "detail", with
    # full-resolution labels for the views once they have come to rest; and
    # one on the spot: "region_search", with the regions to highlight. While
    # it is open it is also told, unasked, of every change of the probe or of
    # the atlas transformation ("pose"): it carries a copy of the placement
    # controls (see create_layout), so those change under it.

    def _on_explorer_message(self, message: dict):
        """A message from the explorer in the browser.  Event loop only."""
        kind = message.get("type")
        if kind == "figure":
            # The locator figure was clicked: send it at full size.
            pn.state.execute(self._send_locator_figure)
        elif kind == "open":
            self._explorer_pending = None
            self._explorer_open_request = self._explorer_request(
                gzip=bool(message.get("gzip", True)))
            pn.state.execute(self._open_explorer)
        elif kind == "detail":
            # Only the latest matters: a view that has moved on does not want
            # the picture of where it was.
            self._explorer_pending = message
            pn.state.execute(self._serve_explorer)
        elif kind == "move_tip":
            # "Move probe tip to cross": a point of the stereotaxic frame.
            point = message.get("point")
            try:
                target = tuple(float(c) for c in point)
            except (TypeError, ValueError):
                return
            if len(target) == 3 and all(math.isfinite(c) for c in target):
                pn.state.execute(functools.partial(self._move_tip_to_point, target))
        elif kind == "region_search":
            # "Highlight regions": the regions matching what was typed, found
            # like those of "Move probe tip to...". In the atlas the explorer
            # holds, whose region indices the reply is in.
            context = self._explorer_context
            if context is None:
                return  # no scene yet (or closed): nothing to highlight in
            try:
                reply = build_region_matches(context.atlas_name, message)
            except Exception as exc:  # noqa: BLE001 - unreadable atlas metadata: no results
                print(f"Region search failed: {exc}")
                reply = {"type": "regions", "token": message.get("token"), "matches": []}
            self.atlas_explorer.send(reply)
        elif kind == "highlights":
            # The "Highlight regions" list changed: kept for the share link.
            context = self._explorer_context
            if context is None or context.atlas_name != self._selected_atlas_name():
                return  # not this atlas's regions
            ids = message.get("ids")
            if isinstance(ids, list) and all(
                    isinstance(i, int) and not isinstance(i, bool) for i in ids):
                self._highlighted_region_ids = tuple(ids[:url_share.MAX_IDS])
        elif kind == "close":
            self._explorer_pending = None
            self._explorer_context = None

    def _explorer_request(self, *, gzip: bool = True) -> ExplorerRequest:
        """Snapshot what the explorer shows.  Event loop only; no atlas reads.

        The same pose, landmark and coordinate convention as the locator
        figure (:meth:`_anatomy_request`), so the two agree.
        """
        atlas_name = self._selected_atlas_name()
        bregma_mode = bool(self.bregma_relative_toggle.value)
        spec = self._origin_spec(atlas_name)
        bregma_um = None
        if bregma_mode or spec["status"] in ("defined", "estimate"):
            bregma_um = self._bregma_origin_um()
        defined_bregma = spec["status"] == "defined" and spec["landmark"] == "bregma"
        # How a position is shown in the coordinate fields: a shift and a sign
        # per axis (see _to_display), read off the function itself.
        offset = self._to_display((0.0, 0.0, 0.0))
        sign = tuple(
            self._to_display(tuple(1.0 if c == axis else 0.0 for c in range(3)))[axis]
            - offset[axis]
            for axis in range(3)
        )
        selected = self.electrodes.selected
        shanks = self.positions_df["shank"].tolist()
        ids = self.positions_df["electrode"].tolist()
        return ExplorerRequest(
            atlas_name=atlas_name,
            placement=self._probe_placement(),
            entry_um=self._entry_atlas_um(),
            bregma_um=bregma_um,
            bregma_label="bregma" if defined_bregma else "bregma (est.)",
            display_offset=tuple(float(c) for c in offset),
            display_sign=sign,
            relative_to=self._landmark_words()[0] if bregma_mode else None,
            # The legend quotes both points as the fields do, like the
            # locator figure's.
            tip_label=tuple(_fval(w) for w in self._tip_inputs),
            entry_label=self._entry_label(),
            electrode_shanks=tuple(shanks),
            electrode_xs=tuple(self.positions_df["x"].tolist()),
            electrode_ys=tuple(self.positions_df["y"].tolist()),
            electrode_selected=tuple(
                Electrode(shank, electrode) in selected
                for shank, electrode in zip(shanks, ids, strict=True)),
            tip_length_um=float(
                PROBE_FEATURES.get(self.probe_subtype, {}).get("tip_length_um", 0.0)),
            gzip=gzip,
            highlighted=self._highlighted_region_ids,
        )

    @pn.io.with_lock
    async def _send_locator_figure(self):
        """Save the locator figure large, off the loop, and send it."""
        try:
            async with _explorer_slots():
                image = await asyncio.to_thread(self._locator_figure_image)
        except Exception as exc:  # noqa: BLE001 - the enlarged view keeps the small image
            print(f"Enlarged locator figure failed: {exc}")
            return
        if image is not None:
            self.atlas_explorer.send({"type": "figure", "mime": image[0], "data": image[1]})

    def _locator_figure_image(self) -> tuple[str, bytes] | None:
        """``(mime type, bytes)`` of the locator figure at full size.

        Runs in a worker thread. Saves the figure the last overlay compute
        drew, as it is: no atlas read, no redraw.
        """
        with self._locator_lock:
            fig = self._locator_fig
            if fig is None:
                return None  # the overlay was cleared in the meantime
            return _figure_image(fig, _LOCATOR_ZOOM_DPI)

    @pn.io.with_lock
    async def _open_explorer(self):
        """Build the explorer's scene off the loop and send it."""
        request = self._explorer_open_request
        try:
            if not anatomy_atlas.is_downloaded(request.atlas_name):
                raise RuntimeError(
                    f"'{request.atlas_name}' is not downloaded yet: compute the atlas "
                    "overlay first.")
            async with _explorer_slots():
                scene = await asyncio.to_thread(build_scene, request)
        except Exception as exc:  # noqa: BLE001 - shown in the explorer rather than raised
            print(f"Atlas explorer failed to open: {exc}")
            self.atlas_explorer.send({"type": "error", "message": str(exc)})
            return
        self._explorer_context = _ExplorerContext(
            atlas_name=request.atlas_name, warp=request.warp, gzip=request.gzip,
            shape=tuple(scene["shape"]), resolution=tuple(scene["resolution"]))
        self.atlas_explorer.send(scene)
        if self._explorer_request(gzip=request.gzip) != request:
            # The probe was moved while the atlas was being read.
            self._send_explorer_pose()

    def _send_explorer_pose(self):
        """Tell the open explorer where the probe and the brain now are.

        Event loop only, and cheap: arithmetic on a snapshot of the widgets,
        no atlas read (the browser already holds the atlas; a new squish or
        tilt only changes how it is sampled). Called by every overlay compute
        once the insertion point is settled, so whatever moved the probe —
        the explorer's own copy of the controls, its "Move probe tip to
        cross" button, a region picked from the search — reaches it.
        """
        context = self._explorer_context
        if context is None:
            return  # no explorer open
        try:
            request = self._explorer_request(gzip=context.gzip)
            if request.atlas_name != context.atlas_name:
                return  # another atlas: not the brain the explorer holds
            pose = build_pose(request, context.shape, context.resolution)
        except Exception as exc:  # noqa: BLE001 - the explorer keeps showing what it has
            print(f"Atlas explorer update failed: {exc}")
            return
        # Detail asked for from now on is of the brain as it now is.
        self._explorer_context = replace(context, warp=request.warp)
        self.atlas_explorer.send(pose)

    @pn.io.with_lock
    async def _move_tip_to_point(self, target: tuple[float, float, float]):
        """Put the probe's tip at a point of the stereotaxic frame (µm)."""
        await self._place_tip(target)

    @pn.io.with_lock
    async def _serve_explorer(self):
        """Answer the explorer's detail requests, the latest first and only.

        One task per session at a time; a request arriving while one is being
        answered replaces whichever was waiting, so a session never has more
        than one read in flight however fast its views move. Across sessions
        the reads share :data:`_EXPLORER_CONCURRENCY` slots.
        """
        if self._explorer_serving:
            return
        self._explorer_serving = True
        try:
            while self._explorer_pending is not None and self._explorer_context is not None:
                message, self._explorer_pending = self._explorer_pending, None
                context = self._explorer_context
                try:
                    async with _explorer_slots():
                        reply = await asyncio.to_thread(
                            self._explorer_detail, context.atlas_name, context.warp,
                            message, context.gzip)
                except Exception as exc:  # noqa: BLE001 - the view keeps what it has
                    print(f"Atlas explorer detail failed: {exc}")
                    reply = {"type": "detail", "token": message.get("token"), "views": []}
                self.atlas_explorer.send(reply)
        finally:
            self._explorer_serving = False

    @staticmethod
    def _explorer_detail(atlas_name, warp, message, compress) -> dict:
        """One detail reply.  Runs in a worker thread."""
        try:
            return build_detail(atlas_name, warp, message, compress=compress)
        finally:
            # Hand back the chunk buffers the read went through (see
            # _compute_anatomy): freed already, this is what unmaps them.
            anatomy_atlas.reclaim_free_memory()

    def _empty_legend_html(self) -> str:
        return (
            '<div style="font-size: 12px; color: #666; padding: 4px 12px;">'
            "No anatomical overlay computed yet."
            "</div>"
        )

    def _anatomy_coord_note_text(self) -> str:
        """Hover help on the Atlas dropdown: coordinate-space note: the fixed tip frame + the atlas's native code.

        Tip coordinates use one fixed frame for every atlas; the atlas's own
        voxel orientation is read and remapped under the hood. We surface that
        native code as an FYI, but only when the atlas is already downloaded so
        switching atlases in the dropdown stays cheap.
        """
        name = self._selected_atlas_name()
        landmark = self._landmark_words()[0]
        native = None
        try:
            if anatomy_atlas.is_downloaded(name):
                native = (
                    anatomy_atlas.orientation_code(name),
                    anatomy_atlas.origin_corner(name),
                )
        except Exception:  # noqa: BLE001 - unreadable atlas metadata: no native orientation
            native = None
        if native:
            code, origin = native
            native_line = (
                f"<b>{name}</b> native voxel orientation: <code>{code}</code> "
                f"(origin {origin})."
            )
        else:
            native_line = (
                f"<b>{name}</b>'s native orientation is shown once the atlas is "
                "downloaded (on first overlay compute)."
            )
        return (
            "Coordinates use a <b>fixed CCF / atlas frame</b>, the same for "
            "every atlas: (0,0,0) is the <b>anterior-superior-right</b> corner, "
            "with AP increasing posteriorly, DV ventrally and ML from the right. "
            f"Tick the <i>Coordinates relative to {landmark}</i> toggle below "
            f"to enter them from {landmark} instead."
            f"\n\n{native_line}"
        )

    def _on_atlas_change(self, *events):
        """Atlas changed: reset bregma/squish/tilt + tip + notes, then recompute.

        The field updates are batched under a recompute guard so a single atlas
        switch triggers one overlay refresh, not one per field changed.
        """
        self._restored_reference_atlas = None  # this atlas starts from its defaults
        self._highlighted_region_ids = ()      # they were the other atlas's regions
        with self._anatomy_recompute_suppressed():
            self._update_reference_params(*events)
            # Landmark-relative coordinates whenever the atlas has a landmark:
            # that is how stereotaxic coordinates are quoted. Flipping the
            # toggle reseeds the tip for the new frame.
            self.bregma_relative_toggle.value = self._landmark_known(
                self._selected_atlas_name())
            self._update_tip_to_atlas_center(*events)
            self._update_anatomy_origin_note(*events)
            self._update_landmark_labels()
            self.bregma_hint.value = self._bregma_hint_text()
            # The tip was just reseeded (and the landmark may have moved), so
            # the insertion point restarts from it whichever mode is active.
            self._reseat_entry_on_tip()
        # Reflect download state in the button label so users know before clicking.
        self._refresh_compute_button()
        name = self._selected_atlas_name()
        if self._anatomy_overlay_active:
            # The recompute locates a pending AC origin on its way through,
            # and puts the insertion point on this atlas's surface.
            self._request_anatomy_recompute()
            return
        self._request_entry_settle()
        if (self._origin_spec(name)["status"] == "ac_pending"
                and anatomy_atlas.is_downloaded(name)):
            # No overlay to do it, but the atlas is local, so the origin can be
            # shown now — once a worker thread has scanned for it.
            pn.state.execute(functools.partial(self._locate_ac_origin, name))

    @pn.io.with_lock
    async def _locate_ac_origin(self, name: str):
        """Derive an atlas's AC origin in a worker thread, then fill the fields.

        The derivation reads every voxel of the annotation (~8 s on a 10 µm
        atlas), so it must not run on the event loop the way it used to on
        every switch to a human or fish atlas.
        """
        try:
            await asyncio.to_thread(anatomy_atlas.derive_origin_from_ac, name)
        except Exception as exc:  # noqa: BLE001 - AC not derivable: banner stays "pending"
            print(f"Anterior-commissure lookup failed: {exc}")
            return
        if self._selected_atlas_name() == name:  # still selected
            self._fill_reference_params()

    def _fill_reference_params(self):
        """Refill the origin fields and banner without triggering a recompute.

        The fields are left alone when a share link filled them for this
        atlas: the link's values are the ones its overlay was made with.
        """
        if self._restored_reference_atlas != self._selected_atlas_name():
            with self._anatomy_recompute_suppressed():
                self._update_reference_params()
        self.bregma_hint.value = self._bregma_hint_text()

    def _refresh_compute_button(self):
        """Label the Compute button by whether the selected atlas is local."""
        downloaded = anatomy_atlas.is_downloaded(self._selected_atlas_name())
        self.compute_anatomy_button.name = _BUTTON_COMPUTE if downloaded else _BUTTON_DOWNLOAD
        self._refresh_region_search(downloaded)

    @contextlib.contextmanager
    def _anatomy_recompute_suppressed(self):
        """Batch field writes so they don't each request an overlay recompute."""
        previous = self._suppress_anatomy_recompute  # re-entrant: batches nest
        self._suppress_anatomy_recompute = True
        try:
            yield
        finally:
            self._suppress_anatomy_recompute = previous

    def _landmark_words(self) -> tuple[str, str]:
        """The atlas's landmark as ``(name in a sentence, field-label prefix)``."""
        lm = self._origin_spec(self.atlas_name_input.value)["landmark"]
        if lm is None:
            return "origin", "Origin"
        if lm == "anterior commissure":
            return "anterior commissure", "AC"
        return lm, lm.capitalize()  # bregma, interaural, …

    def _update_landmark_labels(self):
        """Rename the toggle + coordinate fields to the atlas's landmark.

        e.g. "Coordinates relative to bregma" for rodents, "...to anterior commissure"
        for other vertebrates.
        """
        toggle, prefix = self._landmark_words()
        self.bregma_relative_toggle.name = f"Coordinates relative to {toggle}"
        self.bregma_ap_input.name = f"{prefix} AP (µm)"
        self.bregma_ml_input.name = f"{prefix} ML (µm)"
        self.bregma_dv_input.name = f"{prefix} DV (µm)"

    def _bregma_hint_text(self) -> str:
        """Hover help beside the bregma toggle: explain the estimate, or prompt for one."""
        spec = self._origin_spec(self.atlas_name_input.value)
        status, lm, src = spec["status"], spec["landmark"], spec.get("source", "")
        # A source is either a phrase completing "from …" (the mouse entries)
        # or whole sentences that stand on their own (the rat entries, which
        # quote their measured error); the latter end with a full stop.
        sentences = src.rstrip().endswith(".")
        if status == "defined" and lm == "bregma":  # the stereotaxic-frame rat
            icon = "✓"
            origin = f"{src.rstrip()} " if sentences else f"from {src}. "
            body = (f"<b>Bregma (defined, not an estimate)</b> — {origin}"
                    "Edit only if needed.")
        elif status == "defined":  # AC is the species' established origin (human)
            icon = "✓"
            body = (f"<b>Origin = {lm} (defined)</b> — {src}; the established "
                    "reference for this species. Edit only if needed.")
        elif status == "estimate" and sentences:  # Waxholm-based rats: a fit
            icon = "⚠"
            body = (f"<b>Bregma, tilt and squish: an estimate</b> — {src.rstrip()} "
                    "Edit if you have better values.")
        elif status == "estimate":  # Allen-family mouse
            icon = "⚠"
            body = (f"<b>Bregma estimate (rough)</b> — from {src}. Edit if you "
                    "have better values.")
        elif status == "ac_pending":
            icon = "ℹ"
            body = (f"<b>Origin = {lm}</b> — located from the atlas on the first "
                    "<i>Compute</i>.")
        elif status == "landmark_undefined":  # rodent/cat: bregma, but no value here
            icon = "ℹ"
            body = (f"<b>{lm.capitalize()}</b> is the standard origin for this "
                    f"species, but isn't located in this atlas — set {lm} in the "
                    "fields below.")
        else:  # user_origin — no skull landmark for this species
            icon = "⚠"
            body = ("<b>No skull-bregma landmark</b> for this species — "
                    "coordinates are atlas-defined; set an <b>origin</b> (0,0,0) "
                    "yourself below if you want relative coordinates.")
        return f"{icon} {body}"

    def _update_anatomy_origin_note(self, *events):
        """Refresh the Atlas dropdown's hover help when the selection changes."""
        self.atlas_name_input.description = self._anatomy_coord_note_text()

    def _selected_atlas_name(self) -> str:
        return str(self.atlas_name_input.value).strip()

    def _atlas_tip_center(self, name: str):
        """Atlas center as ``(AP, ML, DV)`` µm, or ``None`` if not readable cheaply.

        Only computed for already-downloaded atlases so it can't trigger a
        download (used on init and on every atlas-selection change).
        """
        name = str(name).strip()
        try:
            if not anatomy_atlas.is_downloaded(name):
                return None
            return anatomy_atlas.volume_center_um(name)
        except Exception:  # noqa: BLE001 - no atlas centre: keep the current tip
            return None

    def _update_tip_to_atlas_center(self, *events):
        """Seed the tip inputs with the selected atlas's center, when available."""
        if self.bregma_relative_toggle.value:
            return  # in bregma mode the tip is relative, not absolute CCF
        center = self._atlas_tip_center(self.atlas_name_input.value)
        if center is None:
            return
        ap, ml, dv = center
        self.tip_ap_input.value = round(ap, 1)
        self.tip_ml_input.value = round(ml, 1)
        self.tip_dv_input.value = round(dv, 1)

    def _bregma_origin_um(self) -> tuple[float, float, float]:
        """The landmark the coordinate fields are measured from in bregma mode."""
        return (
            _fval(self.bregma_ap_input),
            _fval(self.bregma_ml_input),
            _fval(self.bregma_dv_input),
        )

    def _from_display(self, raw: tuple[float, float, float]) -> tuple[float, float, float]:
        """Typed-in coordinates → canonical atlas (AP, ML, DV) µm.

        Identity in absolute mode; folds in the landmark in bregma mode.
        Translation only, so the result is in the *stereotaxic* frame: the
        atlas after its squish and tilt (:meth:`_atlas_warp`). To read the
        annotation there, go through that warp — :meth:`_probe_placement`
        does it for every point of the probe.
        """
        if not self.bregma_relative_toggle.value:
            return raw
        return bregma_to_atlas_um(
            raw, bregma_um=self._bregma_origin_um(), dv_squish=1.0, tilt_deg=0.0
        )

    def _to_display(self, atlas: tuple[float, float, float]) -> tuple[float, float, float]:
        """Canonical atlas (AP, ML, DV) µm → the frame the user is typing in.

        Inverse of :meth:`_from_display`, for showing back a coordinate that
        was computed in atlas space (the mirrored triplet, a snapped surface
        point).
        """
        if not self.bregma_relative_toggle.value:
            return tuple(float(c) for c in atlas)
        return atlas_to_bregma_um(
            atlas, bregma_um=self._bregma_origin_um(), dv_squish=1.0, tilt_deg=0.0
        )

    def _atlas_warp(self) -> AtlasWarp | None:
        """The squish/tilt correction in force, or ``None`` when it is neutral.

        Applies whether coordinates are typed in atlas µm or relative to the
        landmark; either way it pivots about the landmark fields. The
        coordinate fields live in the *stereotaxic* frame: the atlas after
        this warp, which is the brain the locator draws. Anything that must
        land on that drawn brain — the insertion point above all — has to read
        the annotation through it.
        """
        warp = AtlasWarp(
            bregma_um=self._bregma_origin_um(),
            ap_squish=_fval(self.ap_squish_input, 1.0) or 1.0,
            ml_squish=_fval(self.ml_squish_input, 1.0) or 1.0,
            dv_squish=_fval(self.dv_squish_input, 1.0) or 1.0,
            tilt_deg=_fval(self.tilt_input),
        )
        return None if warp.is_identity else warp

    def _tip_atlas_um(self) -> tuple[float, float, float]:
        """Current tip in canonical (AP, ML, DV) µm, honoring bregma mode.

        In the stereotaxic frame (see :meth:`_from_display`), which is the
        atlas frame only while no squish/tilt is set. The single source of
        the tip for the whole overlay path: in Insertion mode the tip is
        derived, but :meth:`_sync_tip_from_entry` keeps it current.
        """
        return self._from_display(tuple(_fval(w) for w in self._tip_inputs))

    def _probe_placement(self) -> ProbePlacement:
        """Where the probe sits right now: tip, angles and the atlas warp.

        The one description of the probe's position that everything showing
        it against the anatomy is computed from — the shanks in the locator,
        the region bands along them and the insertion point — so they cannot
        disagree about where the probe is.
        """
        return ProbePlacement(
            tip_um=self._tip_atlas_um(),
            pitch_deg=_fval(self.pitch_input),
            yaw_deg=_fval(self.yaw_input),
            shank_orientation_deg=_fval(self.shank_orientation_input),
            warp=self._atlas_warp(),
        )

    ###########################################
    ##### Tip / insertion coordinate modes ####
    ###########################################
    #
    # The insertion point is where shank 0 enters the brain. It is never typed
    # in full, because its DV is not the user's to choose — it is the brain
    # surface:
    #
    #   Tip mode        type Tip AP/ML/DV. The insertion point is where that
    #                   trajectory crosses the brain surface; all three Entry
    #                   fields are derived.
    #   Insertion mode  type Entry AP/ML (the craniotomy) and Probe insertion
    #                   depth (how far to lower the probe). Entry DV is the
    #                   brain surface below Entry AP/ML, and the whole tip
    #                   follows from the depth and the angles.
    #
    # "Brain surface" always means the surface of the squished/tilted brain
    # the locator draws (see _atlas_warp), so the marker sits on the picture.

    def _entry_atlas_um(self) -> tuple[float, float, float] | None:
        """Current insertion point in canonical (AP, ML, DV) µm, if known.

        ``None`` while it has not been found yet (atlas not downloaded) or
        when there is none (the trajectory never meets the brain).
        """
        raw = (self.entry_ap_input.value, self.entry_ml_input.value, self._entry_dv)
        if any(v is None for v in raw):
            return None
        return self._from_display(tuple(float(v) for v in raw))

    @contextlib.contextmanager
    def _coord_writes(self):
        """Write coordinate widgets from code without re-entering the pose watcher.

        ``disabled`` is front-end only: a programmatic write to a greyed-out
        field still fires its watchers, and without this guard a derived
        write would sync and recompute a second time.
        """
        previous = self._syncing_coords  # re-entrant: helpers nest these
        self._syncing_coords = True
        try:
            yield
        finally:
            self._syncing_coords = previous

    def _write_entry(self, values):
        """Set the insertion point from display-frame ``(AP, ML, DV)``; ``None`` blanks.

        Entry DV has no field of its own — it is the brain surface, shown to
        the user as the tip's depth below it — so it is kept in ``_entry_dv``.
        Callers write under :meth:`_coord_writes`.
        """
        ap, ml, dv = values
        self.entry_ap_input.value = None if ap is None else round(float(ap), 1)
        self.entry_ml_input.value = None if ml is None else round(float(ml), 1)
        self._entry_dv = None if dv is None else round(float(dv), 1)
        self._update_tip_depth()

    def _update_tip_depth(self, reset: bool = False):
        """Refresh *Probe insertion depth*: insertion point → tip, along the shank.

        The lowest electrode's travel since the shank entered the brain, so
        it is the vertical depth only for a vertical probe. Negative when the
        tip is still above the insertion point; blank when there is none.
        Cheap: no atlas read, the surface is already in the insertion point.

        In Tip mode the depth is derived, so it is always recomputed. In
        Insertion mode it is what the user types, so it is only *filled in*
        when blank and the insertion point is known; ``reset`` forgets a typed
        value, for when the tip has been reseeded and the depth must restart
        from it.
        """
        typed = self.coord_mode_input.value == "Insertion"
        entry = self._entry_atlas_um()
        if typed and not reset and (self.tip_depth_input.value is not None or entry is None):
            return
        depth = None
        if entry is not None:
            up = probe_axis_up(_fval(self.pitch_input), _fval(self.yaw_input))
            depth = round(
                float(np.dot(np.asarray(entry) - np.asarray(self._tip_atlas_um()), up)), 1)
        with self._coord_writes():
            self.tip_depth_input.value = depth

    @staticmethod
    def _write_triplet(widgets, values):
        """Set three coordinate widgets, rounded for display (``None`` blanks one)."""
        for w, v in zip(widgets, values):
            w.value = None if v is None else round(float(v), 1)

    def _sync_tip_from_entry(self):
        """Insertion mode: derive the tip from the entry point, depth and angles.

        The tip sits *Probe insertion depth* down the shank from the insertion
        point. Cheap (no atlas read), so it runs on every edit; only the
        greyed-out Tip fields are ever written. Until the insertion point's
        surface height or the depth is known there is nothing to derive from,
        and the tip is left where it is.
        """
        if self.coord_mode_input.value != "Insertion":
            return
        entry, depth = self._entry_atlas_um(), self.tip_depth_input.value
        if entry is None or depth is None:
            return
        up = probe_axis_up(_fval(self.pitch_input), _fval(self.yaw_input))
        tip = self._to_display(tuple(np.asarray(entry) - float(depth) * up))
        current = [w.value for w in self._tip_inputs]
        if None not in current and np.allclose(current, tip, atol=0.06):
            # Already there to display precision (a mode switch, typically):
            # rewriting would only round away what was typed in Tip mode.
            return
        with self._coord_writes():
            self._write_triplet(self._tip_inputs, tip)

    def _reseat_entry_on_tip(self):
        """Restart the insertion point from the tip, after the tip was reseeded.

        Entry AP/ML take the tip's (exact for a vertical probe), and Entry DV
        and the depth are blanked until :meth:`_settle_entry` finds the surface.
        """
        with self._coord_writes():
            self._write_entry((self.tip_ap_input.value, self.tip_ml_input.value, None))
            self._update_tip_depth(reset=True)

    def _on_pose_input_change(self, *events):
        """Single funnel for every input that moves the probe or the brain surface.

        Deriving the tip must finish *before* the overlay recompute
        snapshots the tip, or it would snapshot a stale one. Routing these
        widgets through one handler (instead of also watching them with
        ``_recompute_anatomy_if_active``) is what guarantees that order.
        """
        if self._syncing_coords:
            return
        self._sync_tip_from_entry()
        self._update_tip_depth()
        if self._suppress_anatomy_recompute:
            return  # a batch of writes; its author refreshes once at the end
        self._refresh_probe_placement()

    def _refresh_probe_placement(self):
        """Put the insertion point back on the surface and redraw the overlay.

        With an overlay on screen its recompute does both (it settles the
        entry before it snapshots); without one only the entry fields need
        refreshing.
        """
        if self._anatomy_overlay_active:
            self._recompute_anatomy_if_active()
        else:
            self._request_entry_settle()

    def _on_coord_mode_change(self, *events):
        """Swap which fields are editable; the probe itself does not move.

        Tip mode types the tip; Insertion mode types the craniotomy (Entry
        AP/ML) and how far to lower the probe (Probe insertion depth), which
        starts from the depth the probe already has.
        """
        tip_active = self.coord_mode_input.value == "Tip"
        for w in self._tip_inputs:
            w.disabled = not tip_active
        self.entry_ap_input.disabled = tip_active
        self.entry_ml_input.disabled = tip_active
        self.tip_depth_input.disabled = tip_active
        if self.entry_ap_input.value is None or self.entry_ml_input.value is None:
            # No insertion point known yet to start from.
            self._reseat_entry_on_tip()
        self._refresh_probe_placement()

    def _entry_settle_key(self) -> tuple:
        """Everything a surface lookup depends on, to detect edits made meanwhile."""
        mode = self.coord_mode_input.value
        if mode == "Tip":
            pose = (self._tip_atlas_um(), _fval(self.pitch_input), _fval(self.yaw_input))
        else:
            pose = (self.entry_ap_input.value, self.entry_ml_input.value)
        return (self._selected_atlas_name(), mode, self.bregma_relative_toggle.value,
                self._bregma_origin_um(), self._atlas_warp(), pose)

    def _request_entry_settle(self) -> bool:
        """Schedule :meth:`_settle_entry`; False if the atlas isn't local.

        Coalesced like the overlay recompute: a burst of keystrokes costs one
        extra lookup, and only one lookup ever runs at a time.
        """
        if not anatomy_atlas.is_downloaded(self._selected_atlas_name()):
            return False
        self._entry_surface_dirty = True
        pn.state.execute(self._drain_entry_settle)
        return True

    @pn.io.with_lock
    async def _drain_entry_settle(self):
        """Run surface lookups until the inputs stop moving."""
        if self._entry_surface_running:
            return
        self._entry_surface_running = True
        try:
            while self._entry_surface_dirty:
                self._entry_surface_dirty = False
                await self._settle_entry()
        finally:
            self._entry_surface_running = False

    @pn.io.with_lock
    async def _settle_entry(self):
        """Put the insertion point on the brain surface for the current pose.

        Tip mode: the insertion point is where the trajectory through the tip
        crosses the surface (its *outermost* crossing, the rule the depth
        readout uses), or blank if the trajectory misses the brain.

        Insertion mode: Entry DV is the surface straight below Entry AP/ML —
        independent of pitch and yaw, so tilting pivots around the craniotomy
        — and the tip is re-derived from it.

        Both read the annotation through :meth:`_atlas_warp`, i.e. they find
        the surface of the brain as the locator draws it. The read happens in
        a worker thread, like every other atlas read in this class. Never
        requests a recompute itself: it also runs inside the overlay drain,
        just before the snapshot.
        """
        name = self._selected_atlas_name()
        if not anatomy_atlas.is_downloaded(name):
            return
        before = self._entry_settle_key()
        placement = self._probe_placement()
        mode, warp = self.coord_mode_input.value, placement.warp
        if mode == "Tip":
            point, pitch, yaw = placement.tip_um, placement.pitch_deg, placement.yaw_deg
        else:
            if self.entry_ap_input.value is None or self.entry_ml_input.value is None:
                return
            # A vertical line through Entry AP/ML: its DV is irrelevant.
            ap, ml, _ = self._from_display(
                (float(self.entry_ap_input.value), float(self.entry_ml_input.value), 0.0)
            )
            point, pitch, yaw = (ap, ml, 0.0), 0.0, 0.0

        def _lookup():
            surface = surface_point_um(
                point, pitch_deg=pitch, yaw_deg=yaw, atlas_name=name, warp=warp
            )
            _ann, voxel = anatomy_atlas.canonical_annotation(name)  # cached by the line above
            return surface, float(np.min(voxel))

        try:
            surface, voxel_um = await asyncio.to_thread(_lookup)
        except Exception as exc:  # noqa: BLE001 - reported to the user, GUI stays usable
            print(f"Surface lookup failed: {exc}")
            _notify("error", f"Could not locate the brain surface: {exc}")
            return
        if self._entry_settle_key() != before:
            return  # edited meanwhile; that edit scheduled its own lookup

        if mode == "Tip":
            with self._coord_writes():
                self._write_entry(
                    (None, None, None) if surface is None else self._to_display(surface)
                )
            return

        current = self._entry_atlas_um()
        if surface is None:
            if current is not None:  # say it once, not on every keystroke
                _notify("warning", "There is no brain below this Entry AP/ML — check the coordinates.")
            self._entry_dv = None
        elif current is None or abs(surface[2] - current[2]) > voxel_um:
            # Within a voxel the entry is already on the surface to the atlas's
            # resolution. Tip mode finds it along the shank on another sampling
            # grid, so the two can disagree by that much; re-settling after a
            # mode switch would nudge the probe for nothing.
            self._entry_dv = round(float(self._to_display(surface)[2]), 1)
        self._update_tip_depth()  # fills a blank depth from the current tip
        self._sync_tip_from_entry()

    ###########################################
    ##### "Move probe tip to..." region search
    ###########################################

    _REGION_SEARCH_PROMPT = "Region acronym or name, e.g. VISp or primary visual"
    _REGION_SEARCH_NEEDS_ATLAS = "Download the atlas first (Compute anatomical overlay)"

    def _refresh_region_search(self, downloaded: bool):
        """Enable the region search only once the atlas (and its region list) is local."""
        if not hasattr(self, "region_search_input"):
            return
        self.region_search_input.disabled = not downloaded
        self.region_search_input.placeholder = (
            self._REGION_SEARCH_PROMPT if downloaded else self._REGION_SEARCH_NEEDS_ATLAS
        )
        self._on_region_query()  # the same text means other regions in another atlas

    def _on_region_query(self, *events):
        """List the regions of the selected atlas matching what has been typed."""
        name = self._selected_atlas_name()
        query = self.region_search_input.value_input or ""
        matches = []
        if query.strip() and anatomy_atlas.is_downloaded(name):
            try:
                matches = search_regions(query, region_catalog(name))
            except Exception as exc:  # noqa: BLE001 - unreadable atlas metadata: no results
                print(f"Region search failed: {exc}")
        # Emptied first and under a guard: swapping the options under a live
        # selection would report whichever old pick survived as a new one.
        self._listing_regions = True
        try:
            self.region_results.value = []
            self.region_results.options = {m.label: m.atlas_id for m in matches}
        finally:
            self._listing_regions = False
        self.region_results.visible = bool(matches)
        if query.strip() and not matches and not self.region_search_input.disabled:
            self.region_search_status.object = self._region_status_html("No region matches.")
        else:
            self.region_search_status.object = ""

    @staticmethod
    def _region_status_html(text: str, color: str = "#555") -> str:
        return f'<div style="font-size: 11px; color: {color}; padding: 2px 0;">{text}</div>'

    def _on_region_picked(self, event):
        """A region was clicked in the result list: move the probe onto it."""
        if self._listing_regions or not event.new:
            return
        region_id = event.new[-1]
        label = next((k for k, v in self.region_results.options.items() if v == region_id),
                     str(region_id))
        # Deselect straight away, so clicking the same region again (after
        # moving the tip elsewhere by hand) is a new pick; the status line
        # below the list says where the tip went.
        self._listing_regions = True
        try:
            self.region_results.value = []
        finally:
            self._listing_regions = False
        pn.state.execute(functools.partial(self._move_tip_to_region, region_id, label))

    @pn.io.with_lock
    async def _move_tip_to_region(self, region_id: int, label: str):
        """Put shank 0 through the middle of a region, leaving the angles alone.

        The shank is aimed at the region's centre in one hemisphere — the one
        the tip is in now, so a probe on the left stays on the left — and the
        tip (the lowest electrode) is put where that shank leaves the region
        at the bottom, so the whole crossing lies on the electrodes. Stopping
        the tip *at* the centre would leave everything below it unrecorded,
        which for a small nucleus is most of it. Both lookups read the
        annotation, so they run in a worker thread.

        The tip is then moved there (:meth:`_place_tip`).
        """
        name = self._selected_atlas_name()
        placement = self._probe_placement()  # the angles and warp to keep
        warp = placement.warp
        tip = np.asarray(placement.tip_um, dtype=float)
        if warp is not None:
            tip = warp.to_atlas(tip)  # the fields are in the warped frame
        try:
            _ann, res = anatomy_atlas.canonical_annotation(name)
            midline_um = (_ann.shape[2] - 1) / 2.0 * float(res[2])
            right = bool(tip[1] <= midline_um)
        except Exception:  # noqa: BLE001 - no volume to ask: default hemisphere
            right = True
        self.region_search_status.object = self._region_status_html(f"Locating {label}…")
        def _locate():
            centre = region_target_um(name, region_id, right)
            if centre is None:
                return None, 0.0
            if warp is not None:
                centre = tuple(float(c) for c in warp.from_atlas(centre))
            # Slide down the shank from the centre to the last point still in
            # the region: that is where the lowest electrode goes.
            through_centre = replace(placement, tip_um=centre)
            y_lo, y_hi = region_span_along_shank(name, region_id, through_centre)
            bottom = through_centre.to_stereotaxic([[0.0, y_lo]])[0]
            return tuple(float(c) for c in bottom), y_hi - y_lo

        try:
            target, span_um = await asyncio.to_thread(_locate)
        except Exception as exc:  # noqa: BLE001 - reported to the user, GUI stays usable
            print(f"Region lookup failed: {exc}")
            self.region_search_status.object = self._region_status_html(
                f"Could not locate {label}: {exc}", "#b00")
            return
        if self._selected_atlas_name() != name:
            return  # another atlas was picked meanwhile; this point is not in it
        if target is None:
            self.region_search_status.object = self._region_status_html(
                f"{label} has no voxels in this atlas's annotation.", "#b00")
            return

        await self._place_tip(target)
        side = "right" if right else "left"
        self.region_search_status.object = self._region_status_html(
            f"Shank 0 now crosses the centre of <b>{label}</b> ({side} hemisphere): "
            f"its lowest {span_um:.0f} µm are in it.", "#2e6b2e")

    @pn.io.with_lock
    async def _place_tip(self, target: tuple[float, float, float]):
        """Move the tip to ``target`` (stereotaxic µm), keeping the angles.

        Only Tip AP/ML/DV are written. Insertion mode derives the tip from
        the craniotomy, so the switch goes to Tip: the tip is what was asked
        to move, and the insertion point then follows it as usual.
        """
        with self._anatomy_recompute_suppressed(), self._coord_writes():
            self._write_triplet(self._tip_inputs, self._to_display(target))
            self._reseat_entry_on_tip()
        if self.coord_mode_input.value != "Tip":
            self.coord_mode_input.value = "Tip"
        # Awaited rather than scheduled: scheduled from inside a coroutine it
        # becomes a task that a one-shot loop (scripts, tests) abandons.
        if self._anatomy_overlay_active:
            self._anatomy_dirty = True
            await self._drain_anatomy_requests()
        else:
            await self._settle_entry()

    def _landmark_known(self, name) -> bool:
        """Whether the atlas comes with a located landmark (bregma, or AC origin).

        Decides the default of the *Coordinates relative to …* toggle.
        """
        return self._origin_spec(name)["status"] in ("defined", "estimate")

    def _origin_spec(self, name) -> dict:
        """Resolve the recommended coordinate origin + banner status for an atlas.

        Rodents use a hardcoded bregma; other vertebrates fall back to the
        anterior commissure (derived from the annotation when downloaded);
        invertebrate / spinal atlases have no point landmark. Cheap unless it
        needs to derive the AC, which only happens for a downloaded atlas.
        """
        name = str(name).strip()
        ref = anatomy_atlas.reference_params(name)
        if ref:
            ref["landmark"] = "bregma"
            ref["status"] = "defined" if ref.get("defined") else "estimate"
            return ref
        spec = {"bregma_um": None, "ap_squish": 1.0, "ml_squish": 1.0,
                "dv_squish": 1.0, "tilt_deg": 0.0, "landmark": None,
                "status": "user_origin", "source": ""}
        landmark = anatomy_atlas.landmark_policy(name)
        if landmark is None:
            return spec  # no skull landmark for this species → user defines origin
        spec["landmark"] = landmark
        if landmark == "anterior commissure":
            # Human (AC-PC): derived from the annotation, but only ever off the
            # event loop — it scans the whole volume (up to ~8 s).  Until that
            # has happened (see _locate_ac_origin and the overlay
            # compute) report it as pending.
            known, ac = anatomy_atlas.peek_origin_from_ac(name)
            if not known:
                spec["status"] = "ac_pending"
                return spec
            if ac is None:
                # AC is the convention but this atlas doesn't delineate it
                # (e.g. the coarse human atlas) → keep the name, user sets it.
                spec["status"] = "landmark_undefined"
                return spec
            spec["bregma_um"] = ac
            spec["status"] = "defined"
            spec["source"] = ("the anterior-commissure decussation, computed "
                              "from this atlas's annotation")
            return spec
        # landmark == "bregma" but no hardcoded value (other rodents / cat):
        # the convention is bregma, but it's a skull point we can't locate here.
        spec["status"] = "landmark_undefined"
        return spec

    def _update_reference_params(self, *events):
        """Fill bregma / per-axis squish / tilt from the atlas's origin spec."""
        spec = self._origin_spec(self.atlas_name_input.value)
        b_ap, b_ml, b_dv = spec["bregma_um"] or (0.0, 0.0, 0.0)
        self.bregma_ap_input.value = round(b_ap, 1)
        self.bregma_ml_input.value = round(b_ml, 1)
        self.bregma_dv_input.value = round(b_dv, 1)
        self.ap_squish_input.value = spec["ap_squish"]
        self.ml_squish_input.value = spec["ml_squish"]
        self.dv_squish_input.value = spec["dv_squish"]
        self.tilt_input.value = spec["tilt_deg"]

    def _on_bregma_toggle(self, *events):
        """Swap the tip defaults for bregma-relative mode."""
        on = bool(self.bregma_relative_toggle.value)
        with self._anatomy_recompute_suppressed(), self._coord_writes():
            if on:
                # Sensible bregma-relative default: at bregma, 4 mm deep.
                self._write_triplet(self._tip_inputs, (0.0, 0.0, 4000.0))
            else:
                self._update_tip_to_atlas_center()
            # The display frame itself just changed, so the insertion point
            # restarts from the reseeded tip whichever mode is active.
            self._reseat_entry_on_tip()
        if not self._suppress_anatomy_recompute:  # else part of a batch (atlas switch)
            self._refresh_probe_placement()

    def _recompute_anatomy_if_active(self, *events):
        """Re-run the overlay on input changes, but only once one exists."""
        if self._suppress_anatomy_recompute:
            return
        if self._anatomy_overlay_active:
            self._request_anatomy_recompute()  # never inline: see _drain_anatomy_requests

    def _update_anatomy_legend(self, bands: list):
        """Render a deduplicated region legend on the right-side panel."""
        if not bands:
            self.anatomy_legend.object = (
                '<div style="font-size: 12px; color: #b00; padding: 4px 12px;">'
                "No regions found at the given pose (probe outside atlas volume?)."
                "</div>"
            )
            return

        # Deduplicate by atlas_id, preserve a stable display order.
        seen = {}
        for band in bands:
            seen.setdefault(band.atlas_id, band)

        rows = []
        for band in sorted(seen.values(), key=lambda b: b.acronym.lower()):
            swatch = "#{:02x}{:02x}{:02x}".format(*band.rgb)
            rows.append(
                f'<div style="display: flex; align-items: center; gap: 8px; padding: 2px 0; font-size: 12px;">'
                f'<span style="display: inline-block; width: 14px; height: 14px; '
                f'background: {swatch}; border: 1px solid #888;"></span>'
                f'<span style="font-weight: bold; min-width: 60px;">{band.acronym}</span>'
                f'<span style="color: #444;">{band.name}</span>'
                f"</div>"
            )
        self.anatomy_legend.object = (
            '<div style="padding: 4px 12px; max-height: 280px; overflow-y: auto;">'
            + "".join(rows)
            + "</div>"
        )

    def apply_url_state(self, encoded: str) -> bool:
        """Restore the GUI state previously serialized via build_share_link.

        Returns True if the state was applied, False if the payload was
        invalid or the embedded probe/subtype is unknown. A link made before
        the anatomy panel and the other controls were part of it restores the
        probe, its settings and the selection, and leaves the rest as it is.
        """
        state = url_share.decode_state(encoded)
        if state is None:
            return False
        if state["probe_type"] not in PROBE_TYPE_MAP:
            return False

        # Setting probe_type triggers on_probe_type_change which rebuilds
        # widgets and clears the selection — must be set first.
        if state["probe_type"] != self.probe_type:
            self.probe_type = state["probe_type"]

        subtype = state["probe_subtype"]
        if subtype is not None and subtype in self.param.probe_subtype.objects:
            self.probe_subtype = subtype

        ref = state["reference_id"]
        if ref is not None and ref in self.param.reference_id.objects:
            self.reference_id = ref

        if state["ap_gain"] is not None:
            self.ap_gain_input.value = float(state["ap_gain"])
        if state["lf_gain"] is not None:
            self.lf_gain_input.value = float(state["lf_gain"])
        if state["hp_filter"] in self.param.hardware_hp_filter_on.objects:
            self.hardware_hp_filter_on = state["hp_filter"]

        if self.electrodes.selected:
            self.electrodes.push_undo_snapshot()
        self.electrodes.clear_selection()
        for shank_id, electrode_id in state["electrodes"]:
            self.electrodes.select(Electrode(shank_id, electrode_id))

        # The other controls, after the probe: switching probe resets the
        # presets, the shanks on offer and the filename.
        if state["legacy_imro"] is not None:
            self.legacy_imro_mode = state["legacy_imro"]
        if state["preset"] in self.param.preset.objects:
            self.preset = state["preset"]
        if state["text_shank"] in self.param.shank_selector.objects:
            self.shank_selector = state["text_shank"]
        if state["electrode_text"] is not None:
            self.electrode_input.value = state["electrode_text"]
        if state["filename"]:
            self.filename_input.value = state["filename"]
            self.update_filename()

        self.update_electrode_colors()
        self.update_electrode_counter()
        self.refresh_undo_buttons()

        if state["anatomy"] is not None:
            self._restore_anatomy_state(state["anatomy"])
        return True

    def _anatomy_share_state(self) -> dict[str, Any]:
        """The anatomy panel as a share link holds it (``url_share._ANATOMY_FIELDS``).

        Whatever is added to the panel or to the atlas explorer that a user
        sets goes here, in :meth:`_restore_anatomy_state` and in
        ``_ANATOMY_FIELDS`` (see *Keeping the link whole* in
        ``pixelmap/utils/url_share.py``).

        Every field of the panel as it reads, derived ones included: the
        insertion point is where the trajectory meets the brain surface, which
        only the atlas knows, so it travels with the link rather than being
        blank until the atlas has been read on arrival.
        """
        return {
            "atlas": self._selected_atlas_name(),
            "overlay": self._anatomy_overlay_active,
            "coord_mode": self.coord_mode_input.value,
            "tip": tuple(w.value for w in self._tip_inputs),
            "entry": (self.entry_ap_input.value, self.entry_ml_input.value, self._entry_dv),
            "depth": self.tip_depth_input.value,
            "pitch": self.pitch_input.value,
            "yaw": self.yaw_input.value,
            "roll": self.shank_orientation_input.value,
            "relative": bool(self.bregma_relative_toggle.value),
            "landmark": tuple(w.value for w in (
                self.bregma_ap_input, self.bregma_ml_input, self.bregma_dv_input)),
            "squish": tuple(w.value for w in (
                self.ap_squish_input, self.ml_squish_input, self.dv_squish_input)),
            "tilt": self.tilt_input.value,
            "region_query": self.region_search_input.value_input,
            "highlights": self._highlighted_region_ids,
        }

    def _restore_anatomy_state(self, anatomy: dict[str, Any]) -> bool:
        """Put the anatomy panel in the state a share link holds.

        The inverse of :meth:`_anatomy_share_state`. False, with the panel
        untouched, when the link's atlas is not one this installation offers:
        its coordinates and transformation would mean nothing in another
        brain.

        Order matters, because the widgets reseed one another: picking an
        atlas refills the landmark, the transformation and the tip, ticking
        the landmark toggle reseeds the tip, and switching the coordinate
        mode restarts the insertion point. So those three go first and the
        fields they reseed after, all as one batch that neither mirrors
        coordinates nor recomputes; the overlay, if the link has one, is
        computed once at the end.
        """
        atlas = anatomy.get("atlas")
        if atlas is not None and atlas not in self.atlas_name_input.options:
            print(f"Share link: atlas '{atlas}' is not available here; anatomy panel left as is.")
            return False

        def put(widget, value):
            # A link is typed by anyone: keep a number within the field's range.
            if value is not None:
                low, high = getattr(widget, "start", None), getattr(widget, "end", None)
                if low is not None:
                    value = max(float(low), value)
                if high is not None:
                    value = min(float(high), value)
            widget.value = value

        with self._anatomy_recompute_suppressed(), self._coord_writes():
            if atlas is not None and atlas != self._selected_atlas_name():
                self.atlas_name_input.value = atlas
            if "relative" in anatomy:
                self.bregma_relative_toggle.value = anatomy["relative"]
            if anatomy.get("coord_mode") in self.coord_mode_input.options:
                self.coord_mode_input.value = anatomy["coord_mode"]

            groups = {
                "landmark": (self.bregma_ap_input, self.bregma_ml_input, self.bregma_dv_input),
                "squish": (self.ap_squish_input, self.ml_squish_input, self.dv_squish_input),
                "tip": self._tip_inputs,
            }
            for name, widgets in groups.items():
                if name in anatomy:
                    for widget, value in zip(widgets, anatomy[name], strict=True):
                        put(widget, value)
            singles = {
                "tilt": self.tilt_input,
                "pitch": self.pitch_input,
                "yaw": self.yaw_input,
                "roll": self.shank_orientation_input,
                "depth": self.tip_depth_input,
            }
            for name, widget in singles.items():
                if name in anatomy:
                    put(widget, anatomy[name])
            if "entry" in anatomy:
                entry_ap, entry_ml, self._entry_dv = anatomy["entry"]
                put(self.entry_ap_input, entry_ap)
                put(self.entry_ml_input, entry_ml)
        if "landmark" in anatomy or "squish" in anatomy or "tilt" in anatomy:
            self._restored_reference_atlas = self._selected_atlas_name()

        query = anatomy.get("region_query")
        if query:
            self.region_search_input.value = query        # what the box shows
            self.region_search_input.value_input = query  # what the search listens to
        # After the atlas, whose selection empties the list. The explorer is
        # given it when it opens.
        self._highlighted_region_ids = tuple(anatomy.get("highlights", ()))

        if anatomy.get("overlay"):
            self._set_anatomy_overlay_active(True)
            # Once the page is up (at once, outside a served session): the
            # compute downloads the atlas if need be, like the Compute button.
            pn.state.onload(self._request_anatomy_recompute)
        elif self._anatomy_overlay_active:
            self.clear_anatomy_overlay()
        return True

    def update_share_link(self):
        """Refresh the share-link text field and update the URL bar."""
        query = self.build_share_link()
        full_url = query
        try:
            location = pn.state.location
            if location is not None:
                origin = (getattr(location, "protocol", "") or "") + "//" + (getattr(location, "hostname", "") or "")
                port = getattr(location, "port", "") or ""
                if port and port not in ("80", "443"):
                    origin = f"{origin}:{port}"
                pathname = getattr(location, "pathname", "") or ""
                if origin.startswith("//"):  # no protocol info available
                    full_url = pathname + query
                else:
                    full_url = origin + pathname + query
                # Reflect the new state in the address bar so it's also copyable from there.
                location.search = query
        except Exception:  # noqa: BLE001, S110 - address-bar update is cosmetic; still copy
            pass
        # Trigger the JS clipboard copy via the hidden TextInput watcher.
        # Counter prefix ensures value always changes so jscallback fires on re-click.
        self._share_link_counter += 1
        self.share_link_trigger.value = f"{self._share_link_counter}:{full_url}"
        self.share_link_button.name = "Copy shareable link to clipboard 🔗"
        self.share_link_output.object = (
            f'<input type="text" readonly value="{full_url}" '
            f'style="width:100%;font-family:monospace;font-size:12px;color:#555;'
            f'border:1px solid #ddd;border-radius:4px;padding:4px 6px;'
            f'background:#f5f5f5;box-sizing:border-box;cursor:text;">'
        )
        _notify("success", "Link copied to clipboard!", duration=3_000)

    def do_undo(self):
        """Roll back to the previous selection snapshot."""
        if self.electrodes.undo():
            self.update_electrode_colors()
            self.update_electrode_counter()
            self.refresh_undo_buttons()

    def do_redo(self):
        """Re-apply a previously-undone selection snapshot."""
        if self.electrodes.redo():
            self.update_electrode_colors()
            self.update_electrode_counter()
            self.refresh_undo_buttons()

    def refresh_undo_buttons(self):
        """Sync the disabled flag of the undo/redo buttons with stack state."""
        if hasattr(self, "undo_button"):
            self.undo_button.disabled = not self.electrodes.can_undo()
        if hasattr(self, "redo_button"):
            self.redo_button.disabled = not self.electrodes.can_redo()

    def build_share_link(self) -> str:
        """Encode the current GUI state as a query string fragment.

        Everything the controls hold: the probe, its recording settings and
        the selection, the legacy-IMRO toggle, the preset and textual-selection
        inputs, the download filename and the anatomy panel, with the regions
        highlighted in the atlas explorer. Not the contents of uploaded files
        (IMRO, activity survey), nor what is only a view of the page (zoom,
        scroll, whether the atlas explorer is open, its cross and its camera).

        A new feature with state of its own (a field, a toggle, a list, a
        mode) is to be added here and to :meth:`apply_url_state` in the same
        change: see *Keeping the link whole* in ``pixelmap/utils/url_share.py``.

        Returns just the query string (e.g. ``?cfg=...``) — the GUI prepends
        the live origin + path on the client side so this method stays
        independent of how the app is being served.
        """
        encoded = url_share.encode_state(
            probe_type=self.probe_type,
            probe_subtype=self.probe_subtype,
            reference_id=self.reference_id,
            ap_gain=self.ap_gain_input.value,
            lf_gain=self.lf_gain_input.value,
            hp_filter=self.hardware_hp_filter_on,
            electrodes=[(e.shank_id, e.electrode_id) for e in self.electrodes.selected],
            legacy_imro=self.legacy_imro_mode,
            preset=self.preset,
            text_shank=self.shank_selector,
            electrode_text=self.electrode_input.value,
            filename=self.filename_input.value,
            anatomy=self._anatomy_share_state(),
        )
        return f"?{url_share.QUERY_PARAM}={encoded}"

    ###################################
    ##### Survey overlay handlers #####
    ###################################

    def load_survey_file(self):
        """Parse an uploaded SpikeGLX survey .txt file and overlay Val on the probe."""
        if self.survey_file_loader.value is None:
            _notify(
                "warning",
                "No survey file found - upload one before clicking this button.",
                duration=10_000,
            )
            return

        file_extension = str(self.survey_file_loader.filename).split(".")[-1].lower()
        if file_extension not in ("txt", "tsv"):
            _notify(
                "error",
                f"You must upload a .txt survey file, not .{file_extension}!",
                duration=10_000,
            )
            return

        content = self.survey_file_loader.value
        if isinstance(content, bytes):
            content = content.decode("utf-8")

        try:
            survey_df = survey.parse_survey_file(content)
        except ValueError as e:
            _notify("error", f"Failed to parse survey file: {e}", duration=10_000)
            return

        try:
            values, n_unmatched = survey.validate_probe_match(survey_df, self.positions_df)
        except ValueError as e:
            _notify("error", str(e), duration=10_000)
            return

        self.survey_values = values

        # Robust percentile bounds, not the raw min/max: a few very active
        # contacts would otherwise flatten the whole heatmap to the dark end of
        # the colormap, making the overlay look like it hadn't loaded at all.
        vmin, vmax = default_survey_range(list(values.values()))

        # Widgets first, colormap second: the range widgets' watchers are
        # suspended while they're updated, so setting the colormap last leaves
        # it as the source of truth for this first render.
        self._set_survey_range_inputs(vmin, vmax, enabled=True)
        self.survey_cmap.low = vmin
        self.survey_cmap.high = vmax
        if self.survey_color_bar is not None:
            self.survey_color_bar.visible = True
            self.survey_color_bar_title.visible = True

        self.update_electrode_colors()
        self._reposition_region_labels()

        msg = f"Loaded survey: {len(values)} contacts mapped."
        if n_unmatched:
            msg += f" {n_unmatched} row(s) did not match the probe and were ignored."
            _notify("warning", msg, duration=10_000)
        else:
            _notify("success", msg, duration=5_000)

    def clear_survey_overlay(self):
        """Remove any loaded survey overlay."""
        if self.survey_values is None:
            return
        self.survey_values = None
        self._set_survey_range_inputs(None, None, enabled=False)
        if self.survey_color_bar is not None:
            self.survey_color_bar.visible = False
            self.survey_color_bar_title.visible = False
        self.update_electrode_colors()
        self._reposition_region_labels()

    def _set_survey_range_inputs(self, vmin, vmax, enabled: bool):
        """Update the vmin/vmax widgets without re-triggering their watchers."""
        if not hasattr(self, "survey_vmin_input"):
            return
        self._survey_range_suspend = True
        try:
            self.survey_vmin_input.disabled = not enabled
            self.survey_vmax_input.disabled = not enabled
            self.survey_vmin_input.value = vmin if vmin is not None else 0.0
            self.survey_vmax_input.value = vmax if vmax is not None else 1.0
        finally:
            self._survey_range_suspend = False

    def _on_survey_range_change(self, _event=None):
        """User edited vmin/vmax — update colormap and redraw."""
        if self._survey_range_suspend or self.survey_values is None:
            return
        low = float(self.survey_vmin_input.value)
        high = float(self.survey_vmax_input.value)
        if high <= low:
            _notify(
                "warning", "Survey vmax must be greater than vmin.", duration=5_000
            )
            return
        self.survey_cmap.low = low
        self.survey_cmap.high = high
        self.update_electrode_colors()

    ######################
    ##### GUI layout #####
    ######################

    def setup_bokeh_plot(self):
        """Setup the Bokeh plot for electrode visualization"""
        # Create custom box select tools with visual distinction
        self.select_mode = None

        select_box_string = "Select Electrodes"
        deselect_box_string = "Deselect Electrodes"
        zigzagselect_box_string = "Zigzag-select Electrodes"
        interleavedselect_box_string = "Interleaved-select Electrodes"
        dependentdeselect_box_string = "Deselect Dependents"
        zigzagdependentdeselect_box_string = "Zigzag-deselect Dependents"

        self.box_select_tool = BoxSelectTool(description=select_box_string, icon=_asset_data_uri("selector.png"))

        self.box_deselect_tool = BoxSelectTool(
            description=deselect_box_string, icon=_asset_data_uri("deselector.png")
        )

        self.box_zigzagselect_tool = BoxSelectTool(
            description=zigzagselect_box_string, icon=_asset_data_uri("zigzag_selector.png")
        )

        self.box_interleavedselect_tool = BoxSelectTool(
            description=interleavedselect_box_string, icon=_asset_data_uri("interleaved_selector.png")
        )

        self.box_dependent_deselect_tool = BoxSelectTool(
            description=dependentdeselect_box_string, icon=_asset_data_uri("dependent_deselector.png")
        )

        self.box_zigzag_dependent_deselect_tool = BoxSelectTool(
            description=zigzagdependentdeselect_box_string,
            icon=_asset_data_uri("zigzag_dependent_deselector.png"),
        )

        # Always-on gesture tools — hidden from toolbar (visible=False).
        # Left-click drag = pan; scroll = zoom.
        # Note: right-click drag zoom is not supported by this Bokeh version.
        pan_tool = PanTool(visible=True)
        wheel_zoom_tool = WheelZoomTool(visible=False)

        # Tap and hover are always active but don't need toolbar buttons.
        tap_tool = TapTool(description="Tap to select/deselect single electrode", visible=False)
        hover_tool = HoverTool(
            visible=False,
            tooltips=[
                ("Electrode", "@electrode_id"),
                ("Shank", "@shank_id"),
                ("Z position", "@y μm"),
                ("Status", "@status"),
                ("Survey value", "@val"),
                ("Region", "@region"),
            ],
        )

        # Toolbar only shows the selection tools and reset.
        tools = [
            ResetTool(),
            pan_tool,
            wheel_zoom_tool,
            hover_tool,
            tap_tool,
            self.box_select_tool,
            self.box_deselect_tool,
            self.box_zigzagselect_tool,
            self.box_interleavedselect_tool,
            self.box_dependent_deselect_tool,
            self.box_zigzag_dependent_deselect_tool,
        ]

        self.plot = figure(
            sizing_mode="stretch_width",
            height=self.probe_plot_height,
            tools=tools,
            title=f"Neuropixels {self.probe_type} Electrode Layout",
            toolbar_location="right",
            active_drag=pan_tool,
            active_scroll=wheel_zoom_tool,
        )
        self.plot.toolbar.logo = None

        # Region bands must be added *before* the electrode rects so they
        # render behind everything else.
        self.setup_region_bands()

        # Create electrode data and visualization
        self.create_electrode_data()
        self.setup_electrode_visualization()
        # Restrict hover tool to electrode rectangles only (prevents ??? on overlay glyphs)
        hover_tool.renderers = [self.electrode_renderer]
        # Selection tools hit only what shares the electrode data. Left on "auto",
        # a tap on a shared outline renderer selects that one outline and Bokeh
        # dims all the others.
        electrode_renderers = [self.electrode_renderer, self.survey_bar_renderer]
        for tool in self.plot.select({"type": (TapTool, BoxSelectTool)}):
            tool.renderers = electrode_renderers

        # Set initial y_range so only the bottom third of the probe is visible:
        # probe tips pinned at the bottom, top two-thirds hidden above the frame.
        all_y = self.electrode_source.data["y"]
        _min_y = min(all_y)
        _max_y = max(all_y)
        _probe_height = _max_y - _min_y
        _tip_overhang = _probe_height * 0.08  # matches tip_height ratio in add_shank_outlines
        self.plot.y_range = Range1d(
            start=_min_y - _tip_overhang - 300,     # a little below the tip
            end=_min_y + _probe_height / 3,          # 1/3 of probe height up from tip
        )

        self.setup_interactions()  # Only necessary for the tap tool

        # Survey overlay color bar (hidden until a survey is loaded).
        # Title is a separate annotation so text_align="center" is honored
        # over the full bar width.
        self.survey_color_bar = ColorBar(
            color_mapper=self.survey_cmap,
            label_standoff=6,
            location="bottom",
            orientation="horizontal",
            height=15,
            width=300,
            visible=self.survey_values is not None,
        )
        self.survey_color_bar_title = Title(
            text="Survey value",
            align="center",
            text_font_size="11px",
            text_font_style="normal",
            visible=self.survey_values is not None,
        )
        self.plot.add_layout(self.survey_color_bar, "above")
        self.plot.add_layout(self.survey_color_bar_title, "above")

        # Hidden data source for tool state communication and CustomJS to monitor tool changes
        self.tool_state_source = ColumnDataSource(data={"active_tool": [""]})
        self.setup_tool_monitoring(
            select_box_string, deselect_box_string, zigzagselect_box_string,
            interleavedselect_box_string, dependentdeselect_box_string,
            zigzagdependentdeselect_box_string,
        )

    def setup_interactions(self):
        """Setup click and selection interactions"""
        # Set up the TapTool to enable single electrode selection
        tap_tool = self.plot.select_one(TapTool)
        if tap_tool:
            tap_tool.callback = CustomJS(
                args={"source": self.electrode_source},
                code="""
                console.log('Tap tool activated');
                const indices = source.selected.indices;
                console.log('Selected indices:', indices);
            """,
            )

        # Python callbacks for interactions - this is the key part
        self.electrode_source.selected.on_change(
            "indices", guarded("electrode selection")(self.on_electrode_selection)
        )

    def setup_tool_monitoring(
        self, select_box_string, deselect_box_string, zigzagselect_box_string,
        interleavedselect_box_string, dependentdeselect_box_string,
        zigzagdependentdeselect_box_string,
    ):
        """JS callback to expose active tools in toolbar"""
        # workaround https://stackoverflow.com/questions/58210752/how-to-get-currently-active-tool-in-bokeh-figure

        js_code = """
        let tools_info = 'Could not check tools';
        const tools = cb_obj.origin.toolbar.tools;

        if (tools && tools.length > 0) {
            // Find our specific tools
            let select_tool = null;
            let deselect_tool = null;
            let zigzagselect_tool = null;
            let interleavedselect_tool = null;
            let dependentdeselect_tool = null;
            let zigzagdependentdeselect_tool = null;

            tools.forEach((tool, index) => {
                if (tool.description === select_box_string) {
                    select_tool = tool;
                }
                if (tool.description === deselect_box_string) {
                    deselect_tool = tool;
                }
                if (tool.description === zigzagselect_box_string) {
                    zigzagselect_tool = tool;
                }
                if (tool.description === interleavedselect_box_string) {
                    interleavedselect_tool = tool;
                }
                if (tool.description === dependentdeselect_box_string) {
                    dependentdeselect_tool = tool;
                }
                if (tool.description === zigzagdependentdeselect_box_string) {
                    zigzagdependentdeselect_tool = tool;
                }
            });

            if (select_tool && deselect_tool && zigzagselect_tool && interleavedselect_tool && dependentdeselect_tool && zigzagdependentdeselect_tool) {
                if (select_tool.active) {
                    tools_info = 'select';
                } else if (deselect_tool.active) {
                    tools_info = 'deselect';
                } else if (zigzagselect_tool.active) {
                    tools_info = 'zigzag_select';
                } else if (interleavedselect_tool.active) {
                    tools_info = 'interleaved_select';
                } else if (dependentdeselect_tool.active) {
                    tools_info = 'dependent_deselect';
                } else if (zigzagdependentdeselect_tool.active) {
                    tools_info = 'zigzag_dependent_deselect';
                } else {
                    tools_info = 'neither_active';
                }
            } else {
                tools_info = 'tools_not_found';
            }
        }

        tool_state.data = {active_tool: [tools_info]};
        """
        # Pass descriptions as values so overlapping names cannot corrupt
        # each other through order-dependent placeholder replacement.
        JS_selection_monitor = CustomJS(args={
            "tool_state": self.tool_state_source,
            "select_box_string": select_box_string,
            "deselect_box_string": deselect_box_string,
            "zigzagselect_box_string": zigzagselect_box_string,
            "interleavedselect_box_string": interleavedselect_box_string,
            "dependentdeselect_box_string": dependentdeselect_box_string,
            "zigzagdependentdeselect_box_string": zigzagdependentdeselect_box_string,
        }, code=js_code)

        # Hack - monitor random GUI events to trigger javascript fetch of selection box type
        self.plot.js_on_event("selectiongeometry", JS_selection_monitor)  # Selection events
        self.plot.js_on_event("tap", JS_selection_monitor)  # Plot clicks
        self.plot.js_on_event(events.MouseMove, JS_selection_monitor)  # Mouse move
        self.tool_state_source.on_change(
            "data", guarded("selection tool change")(self.on_tool_state_change)
        )

    def on_tool_state_change(self, attr, old, new):
        """Handle tool detection during selection"""
        if new.get("active_tool"):
            active_tool = new["active_tool"][0]
            print(f"Selection made with tool: {active_tool}")

            if active_tool == "select":
                self.select_mode = "select"
                print("→ SELECT box activated")
            elif active_tool == "deselect":
                self.select_mode = "deselect"
                print("→ DESELECT box activated")
            elif active_tool == "zigzag_select":
                self.select_mode = "zigzag_select"
                print("→ ZIGZAG-SELECT box activated")
            elif active_tool == "interleaved_select":
                self.select_mode = "interleaved_select"
                print("→ INTERLEAVED-SELECT box activated")
            elif active_tool == "dependent_deselect":
                self.select_mode = "dependent_deselect"
                print("→ DESELECT-DEPENDENTS box activated")
            elif active_tool == "zigzag_dependent_deselect":
                self.select_mode = "zigzag_dependent_deselect"
                print("→ ZIGZAG-DESELECT-DEPENDENTS box activated")
            else:
                self.select_mode = "select"
                print(f"→ Unexpected result: {active_tool}, defaulting to SELECT box")

    def _build_subtype_options(self):
        """Dict of {'NP2013 – Description (SpikeGLX probe type: 2013, IMRO format: imro_np2013)': 'NP2013'} for the current probe_type."""
        return {
            (
                f"{pn_} \u2013 {PROBE_FEATURES[pn_]['probe_name']}"
                f" (SpikeGLX probe type: {PROBE_FEATURES[pn_]['SpikeGLX_probe_type']},"
                f" IMRO format: {PROBE_FEATURES[pn_]['IMRO_format']})"
            ): pn_
            for pn_ in PROBE_TYPE_MAP[self.probe_type]
        }

    # JavaScript injected alongside the probe-subtype selector:
    # - Stores full "NP2013 – Description" labels on init / option change.
    # - On mousedown (dropdown opens): restores full labels so the list shows descriptions.
    # - On change / blur (dropdown closes): collapses the selected option back to part number only.
    _SUBTYPE_SELECT_JS = """
<script>
(function () {
    function setupSelect(sel) {
        var full = {};
        function readLabels() {
            full = {};
            for (var i = 0; i < sel.options.length; i++)
                full[sel.options[i].value] = sel.options[i].text;
        }
        function collapseSelected() {
            var v = sel.value;
            for (var i = 0; i < sel.options.length; i++)
                if (sel.options[i].value === v) sel.options[i].text = v;
        }
        function expandAll() {
            for (var i = 0; i < sel.options.length; i++)
                sel.options[i].text = full[sel.options[i].value] || sel.options[i].value;
        }
        // Re-read labels when Bokeh rewrites the <option> list (probe-type change).
        new MutationObserver(function () {
            readLabels();
            setTimeout(collapseSelected, 50);
        }).observe(sel, { childList: true });
        sel.addEventListener('mousedown', expandAll);
        sel.addEventListener('change',    function () { setTimeout(collapseSelected, 50); });
        sel.addEventListener('blur',      function () { setTimeout(collapseSelected, 50); });
        readLabels();
        collapseSelected();
    }
    function init() {
        var wrap = document.querySelector('.probe-subtype-select');
        if (!wrap) { setTimeout(init, 200); return; }
        var sel = wrap.querySelector('select');
        if (!sel) { setTimeout(init, 200); return; }
        setupSelect(sel);
    }
    init();
})();
</script>
"""

    def create_widgets(self):
        """Create Panel widgets"""
        # Probe group selector
        self.probe_type_selector = pn.Param(
            self,
            parameters=["probe_type"],
            widgets={"probe_type": {"type": pn.widgets.Select, "width": 300, "margin": 0}},
            show_name=False,
        )
        # Probe subtype selector – uses pn.Param for correct label/tooltip/sizing,
        # then overrides options with a descriptive dict so the dropdown shows
        # "NP2013 – Description" while the param value stays the bare part number.
        self.probe_subtype_selector = pn.Param(
            self,
            parameters=["probe_subtype"],
            widgets={"probe_subtype": {
                "type": pn.widgets.Select,
                "width": 140,
                "margin": 0,
                "css_classes": ["probe-subtype-select"],
            }},
            show_name=False,
        )
        # Grab the underlying widget and replace its options with the descriptive dict.
        # pn.Param's auto-sync fires synchronously when probe_subtype.objects changes,
        # so our override in load_probe_data (which runs after) always wins.
        self._subtype_widget = self.probe_subtype_selector._widgets["probe_subtype"]
        self._subtype_widget.options = self._build_subtype_options()
        # Zero-height pane that injects the collapse/expand JS (placed in layout alongside the widget)
        self._subtype_js_pane = pn.pane.HTML(self._SUBTYPE_SELECT_JS, height=0, margin=0)
        _legacy_cb = pn.widgets.Checkbox(name="", value=self.legacy_imro_mode)
        _legacy_cb.link(self, value="legacy_imro_mode", bidirectional=True)
        self.legacy_imro_mode_checkbox = pn.Row(
            _legacy_cb,
            pn.pane.HTML(
                'Make legacy IMRO (SpikeGLX pre-20260115 - see '
                '<a href="https://billkarsh.github.io/SpikeGLX/help/imroTables/#probe-type" target="_blank">🔗</a>)',
                margin=(3, 0, 0, 0),
            ),
            align="start",
        )

        # Preset selector
        self.preset_selector = pn.Param(
            self,
            parameters=["preset"],
            widgets={"preset": {"type": pn.widgets.Select, "margin": 0}},
            show_name=False,
        )

        # Apply preset button
        self.apply_button = pn.widgets.Button(name="Apply Preset", button_type="primary", width=250)
        self.apply_button.on_click(lambda event: self.apply_preset())

        # Clear selection button (moved to top, orange styling)
        self.clear_button = pn.widgets.Button(
            name="Clear Selection",
            button_type="danger",
            width=120,
            margin=(0, 10, 10, 10),
            align="center",
        )
        self.clear_button.on_click(lambda event: self.clear_selection())

        # Shank selector for text input
        self.shank_selector_widget = pn.Param(
            self,
            parameters=["shank_selector"],
            widgets={"shank_selector": {"type": pn.widgets.Select, "margin": 0}},
            show_name=False,
        )

        # Electrode input
        self.electrode_input = pn.widgets.TextInput(
            name="Electrode Selection", placeholder="e.g., 1,2,3,5,7 or 1-5,7", width=300
        )

        # Apply electrode input button
        self.apply_input_button = pn.widgets.Button(
            name="Add Electrodes to Selection", button_type="primary", width=250
        )
        self.apply_input_button.on_click(lambda event: self.apply_electrode_input())

        # IMRO directory and filename inputs (split into two)
        self.filename_input = pn.widgets.TextInput(
            name="Filename of the downloads (omit extension)",
            value=f"manual_selection_{self.probe_type}",  # default filename defined here
            width=300,
            margin=(0, 0, 0, 30)
        )

        # Download buttons creation
        # (in their own function to handle their reactive appearance)
        self.create_download_buttons()

        # Prominent electrode counter (moved to top)
        self.electrode_counter = pn.pane.HTML(
            """
            <div style="background: #f0f8ff; border: 2px solid #4a90e2; border-radius: 8px;
                        padding: 12px; text-align: center; font-size: 16px; font-weight: bold;
                        color: #2c3e50;">
                Selected Electrodes: 0/384
            </div>
            """,
            width=300,
            margin=(30, 10, 10, 10),
            align="center",
        )

        # Bokeh pane - let the Bokeh figure's own sizing_mode/height control rendering.
        # Do not impose Panel-level height; the container crops via CSS overflow.
        self.plot_pane = pn.pane.Bokeh(self.plot)

        # Reference and gain inputs
        self.reference_selector_widget = pn.Param(
            self,
            parameters=["reference_id"],
            widgets={"reference_id": {"type": pn.widgets.Select, "width": 140, "margin": 0}},
            show_name=False,
        )

        self.ap_gain_input = pn.widgets.FloatInput(
            name="High-pass 'ap' gain", value=self.ap_gain_default, step=1e-1, start=0, end=5000, width=140
        )

        self.lf_gain_input = pn.widgets.FloatInput(
            name="Low-pass 'lf' gain", value=self.lf_gain_default, step=1e-1, start=0, end=5000, width=140
        )

        self.hardware_hp_filter_on_selector_widget = pn.Param(
            self,
            parameters=["hardware_hp_filter_on"],
            widgets={"hardware_hp_filter_on": {"type": pn.widgets.Select, "width": 300, "margin": 0}},
            show_name=False,
        )

        # Gains and hardware filter: only some IMRO tables carry them, so the
        # section is shown only for the part numbers that do (see
        # _update_gain_section_visibility).
        self.gain_settings_section = pn.Column(
            pn.pane.Markdown("<b>Gains and filter (1.0-format IMRO):</b>", margin=(0, 0, -15, 10)),
            self.hardware_hp_filter_on_selector_widget,
            pn.Row(
                self.ap_gain_input,
                self.lf_gain_input,
                sizing_mode="stretch_width",
            ),
            sizing_mode="stretch_width",
            margin=(0, 0),
        )
        self._update_gain_section_visibility()

        # Undo / redo widgets
        self.undo_button = pn.widgets.Button(
            name="↶ Undo",
            button_type="default",
            disabled=True,
            width=120,
            margin=(0, 5, 5, 5),
            css_classes=["pixelmap-undo"],
        )
        self.redo_button = pn.widgets.Button(
            name="↷ Redo",
            button_type="default",
            disabled=True,
            width=120,
            margin=(0, 5, 5, 5),
            css_classes=["pixelmap-redo"],
        )
        self.undo_button.on_click(lambda event: self.do_undo())
        self.redo_button.on_click(lambda event: self.do_redo())

        # Keyboard shortcuts (Cmd/Ctrl+Z, Cmd/Ctrl+Shift+Z) trigger the buttons
        # via a one-time document-level keydown listener. Wrapped in a guard so
        # repeated session loads do not stack listeners.
        self.undo_keyboard_pane = pn.pane.HTML(
            """
            <script>
            (function() {
              if (window._pixelmapUndoBound) return;
              window._pixelmapUndoBound = true;
              const clickFirst = (sel) => {
                const el = document.querySelector(sel + " button");
                if (el && !el.disabled) el.click();
              };
              document.addEventListener("keydown", (e) => {
                const tag = (e.target && e.target.tagName) || "";
                if (tag === "INPUT" || tag === "TEXTAREA") return;
                if (!(e.metaKey || e.ctrlKey)) return;
                if (!e.key || e.key.toLowerCase() !== "z") return;
                e.preventDefault();
                clickFirst(e.shiftKey ? ".pixelmap-redo" : ".pixelmap-undo");
              });
            })();
            </script>
            """,
            width=0,
            height=0,
            margin=0,
        )

        # Share-link widgets
        self.share_link_button = pn.widgets.Button(
            name="Get shareable link 🔗", button_type="primary", sizing_mode="stretch_width"
        )
        self.share_link_output = pn.pane.HTML("", sizing_mode="stretch_width", margin=(0, 0))
        # Hidden trigger: when Python sets its value the JS callback fires and
        # copies the URL to the clipboard automatically.
        self._share_link_counter = 0
        self.share_link_trigger = pn.widgets.TextInput(value="", visible=False)
        # Value format: "{counter}:{url}" — counter always increments so the
        # value always changes, guaranteeing the JS callback fires on re-clicks.
        self.share_link_trigger.jscallback(value="""
            if (cb_obj.value) {
                var idx = cb_obj.value.indexOf(':');
                var url = idx >= 0 ? cb_obj.value.slice(idx + 1) : cb_obj.value;
                navigator.clipboard.writeText(url).catch(function(e) {
                    console.warn('Clipboard copy failed:', e);
                });
            }
        """)
        self.share_link_button.on_click(lambda event: self.update_share_link())

        # Anatomy widgets
        atlas_options, atlas_default = self._available_atlases()
        self.atlas_name_input = pn.widgets.Select(
            name="Atlas",
            value=atlas_default,
            options=atlas_options,
            sizing_mode="stretch_width",
            margin=(5, 0),
        )
        # Default the tip to the atlas center (mid-brain) when we can read it
        # cheaply; otherwise fall back to a reasonable fixed coordinate.
        # With a located landmark, coordinates default to being relative to
        # it (the toggle below starts ticked): at the landmark, 4 mm deep.
        landmark_default = self._landmark_known(atlas_default)
        if landmark_default:
            default_ap, default_ml, default_dv = 0.0, 0.0, 4000.0
        else:
            default_ap, default_ml, default_dv = (
                self._atlas_tip_center(atlas_default) or (5000.0, 2500.0, 3000.0)
            )
        self.tip_ap_input = pn.widgets.FloatInput(
            name="Tip AP (µm)", value=round(default_ap, 1), step=10.0, sizing_mode="stretch_width", margin=(5, 2)
        )
        self.tip_ml_input = pn.widgets.FloatInput(
            name="Tip ML (µm)", value=round(default_ml, 1), step=10.0, sizing_mode="stretch_width", margin=(5, 2)
        )
        self.tip_dv_input = pn.widgets.FloatInput(
            name="Tip DV (µm)", value=round(default_dv, 1), step=10.0, sizing_mode="stretch_width", margin=(5, 2)
        )
        # The probe is placed either by its tip or by its insertion point
        # (craniotomy AP/ML + insertion depth); derived fields are greyed out and
        # follow live. See "Tip / insertion coordinate modes".
        self.coord_mode_input = pn.widgets.RadioButtonGroup(
            name="Coordinate entry", options=["Tip", "Insertion"], value="Tip",
            button_type="default", sizing_mode="stretch_width", margin=(8, 2, 2, 2),
        )
        # Blank until the surface has been read from the atlas (first Compute,
        # or the first pose edit once the atlas is local): the insertion point
        # is where the trajectory meets the brain, which only the atlas knows.
        self.entry_ap_input = pn.widgets.FloatInput(
            name="Entry AP (µm)", value=None, step=10.0,
            sizing_mode="stretch_width", margin=(5, 2), disabled=True,
        )
        self.entry_ml_input = pn.widgets.FloatInput(
            name="Entry ML (µm)", value=None, step=10.0,
            sizing_mode="stretch_width", margin=(5, 2), disabled=True,
        )
        # Entry DV is never typed nor shown as such: it is the brain surface,
        # which reads more usefully as how far the tip sits below it. Derived
        # in Tip mode; in Insertion mode it is typed, and places the tip.
        self._entry_dv = None  # display-frame DV of the insertion point
        self.tip_depth_input = pn.widgets.FloatInput(
            name="Probe insertion depth (µm)", value=None, step=10.0,
            sizing_mode="stretch_width", min_width=150, margin=(5, 2), disabled=True,
        )
        # Grouped for the sync helpers, in (AP, ML, DV) order.
        self._tip_inputs = (self.tip_ap_input, self.tip_ml_input, self.tip_dv_input)
        self.pitch_input = pn.widgets.FloatInput(
            name="Pitch (AP tilt; °)", value=0.0, step=1.0,
            description="<b>Pitch</b> = AP tilt (probe leaning forward / backward).",
            start=-90.0, end=90.0, sizing_mode="stretch_width", margin=(5, 2),
        )
        self.yaw_input = pn.widgets.FloatInput(
            name="Yaw (ML tilt; °)", value=0.0, step=1.0,
            description="<b>Yaw</b> = ML tilt (probe leaning left / right).",
            start=-90.0, end=90.0, sizing_mode="stretch_width", margin=(5, 2),
        )
        self.shank_orientation_input = pn.widgets.FloatInput(
            name="Roll (rotation; °)", value=0.0, step=1.0,
            description=(
                "<b>Roll</b> = rotation about the probe's own long axis, i.e. the "
                "direction of shanks 0→3 in the horizontal plane; 0° = lateral "
                "(+ML), 90° = anterior (+AP)."
            ),
            start=-180.0, end=360.0, sizing_mode="stretch_width", margin=(5, 2),
        )
        # Optional bregma-relative coordinate mode + per-atlas calibration,
        # prefilled with published estimates (see anatomy.atlas.reference_params).
        ref = anatomy_atlas.reference_params(atlas_default) or {
            "bregma_um": (0.0, 0.0, 0.0), "ap_squish": 1.0, "ml_squish": 1.0,
            "dv_squish": 1.0, "tilt_deg": 0.0,
        }
        b_ap, b_ml, b_dv = ref["bregma_um"]
        self.bregma_relative_toggle = pn.widgets.Checkbox(
            name="Tip relative to bregma", value=landmark_default,
            margin=(6, 0, 0, 0),  # natural width, so its "?" sits right after the label
        )
        self.bregma_ap_input = pn.widgets.FloatInput(
            name="Bregma AP (µm)", value=round(b_ap, 1), step=10.0, sizing_mode="stretch_width", margin=(5, 2)
        )
        self.bregma_ml_input = pn.widgets.FloatInput(
            name="Bregma ML (µm)", value=round(b_ml, 1), step=10.0, sizing_mode="stretch_width", margin=(5, 2)
        )
        self.bregma_dv_input = pn.widgets.FloatInput(
            name="Bregma DV (µm)", value=round(b_dv, 1), step=10.0, sizing_mode="stretch_width", margin=(5, 2)
        )
        # Per-axis squish + AP tilt warp the atlas about the landmark above,
        # whichever frame the coordinates are typed in.
        self.dv_squish_input = pn.widgets.FloatInput(
            name="DV squish", value=ref["dv_squish"], step=0.005, sizing_mode="stretch_width", margin=(5, 2)
        )
        self.ap_squish_input = pn.widgets.FloatInput(
            name="AP squish", value=ref["ap_squish"], step=0.005, sizing_mode="stretch_width", margin=(5, 2)
        )
        self.ml_squish_input = pn.widgets.FloatInput(
            name="ML squish", value=ref["ml_squish"], step=0.005, sizing_mode="stretch_width", margin=(5, 2)
        )
        self.tilt_input = pn.widgets.FloatInput(
            name="AP tilt°", value=ref["tilt_deg"], step=0.5, sizing_mode="stretch_width", margin=(5, 2)
        )
        # "Move probe tip to...": search the selected atlas's regions by
        # acronym or name and drop the tip in the middle of the one picked.
        self._listing_regions = False
        self.region_search_input = pn.widgets.TextInput(
            name="", placeholder=self._REGION_SEARCH_PROMPT,
            sizing_mode="stretch_width", margin=(0, 2, 4, 2),
        )
        self.region_results = pn.widgets.MultiSelect(
            name="", options={}, value=[], size=6, visible=False,
            sizing_mode="stretch_width", margin=(0, 2, 2, 2),
        )
        self.region_search_status = pn.pane.HTML("", sizing_mode="stretch_width", margin=(0, 2))
        self.region_search_title = pn.pane.HTML(
            '<div style="font-size: 12px; font-weight: bold;">Move probe tip to... 🎯</div>',
            margin=(8, 0, 2, 0),
        )
        self.region_search_hint = pn.widgets.TooltipIcon(
            value=(
                "Search the selected atlas for a region by acronym or name, then "
                "click a result: the probe moves so that shank 0 crosses the "
                "centre of that region, in the hemisphere it is already in, with "
                "its lowest electrode at the bottom of the region. Pitch, yaw and "
                "roll are kept."
            ),
            margin=(6, 0, 0, 4),
        )
        self.region_search_input.param.watch(self._on_region_query, "value_input")
        self.region_results.param.watch(self._on_region_picked, "value")
        # Explanations live behind hover "?" icons rather than in the panel:
        # widgets that take a label carry theirs (``description``); the toggle
        # and the section title, which cannot, get a TooltipIcon beside them.
        self.atlas_transform_title = pn.pane.HTML(
            '<div style="font-size: 12px; font-weight: bold;">Atlas transformation</div>',
            margin=(8, 0, 2, 0),
        )
        self.atlas_transform_hint = pn.widgets.TooltipIcon(
            value=(
                "Some volumes, like the Allen mouse atlas, are not in stereotaxic "
                "coordinates: they are designed for post-hoc registration rather "
                "than pre-surgery trajectory planning. You may therefore find that "
                "you need to consistently apply some tilt and squish to the volume "
                "(tilt applies around bregma). The defaults below for the mouse "
                "Allen atlas were settled on by Julie Fabre in the Harris and "
                "Carandini lab (<a href='https://github.com/Julie-Fabre/"
                "awesome_neuropixels/blob/main/AtlasScaling.md' target='_blank'>"
                "AtlasScaling.md</a>; click the icon to pin this note, then "
                "follow the link)."
            ),
            margin=(6, 0, 0, 4),
        )
        self.bregma_hint = pn.widgets.TooltipIcon(
            value=self._bregma_hint_text(), margin=(4, 0, 0, 4),
        )
        self.atlas_name_input.description = self._anatomy_coord_note_text()
        self.atlas_name_input.param.watch(self._on_atlas_change, "value")
        self.bregma_relative_toggle.param.watch(self._on_bregma_toggle, "value")

        # atlas_name + bregma toggle do their own batched recompute (via
        # _on_atlas_change / _on_bregma_toggle), so they're not in these lists.

        # Inputs that move the probe: these must mirror the other coordinate
        # triplet *before* the overlay recomputes, so they go through one
        # handler rather than also being watched by the recompute directly.
        for _w in (*self._tip_inputs, self.entry_ap_input, self.entry_ml_input,
                   self.tip_depth_input, self.pitch_input, self.yaw_input):
            _w.param.watch(self._on_pose_input_change, "value")

        # Roll (shank orientation) spins the shanks *around* the shank-0 axis, so it
        # moves neither the tip nor the insertion point: recompute only.
        self.shank_orientation_input.param.watch(self._recompute_anatomy_if_active, "value")
        # The landmark and the squish / tilt reshape the brain the coordinates
        # are measured against, so they move its surface — and with it the
        # insertion point — even though no coordinate field changed.
        for _w in (self.bregma_ap_input, self.bregma_ml_input, self.bregma_dv_input,
                   self.dv_squish_input, self.ap_squish_input, self.ml_squish_input,
                   self.tilt_input):
            _w.param.watch(self._on_pose_input_change, "value")
        self.coord_mode_input.param.watch(self._on_coord_mode_change, "value")
        self._update_landmark_labels()  # name the toggle/fields for the default atlas
        self.compute_anatomy_button = pn.widgets.Button(
            name=_BUTTON_COMPUTE, button_type="primary",
            sizing_mode="stretch_width", margin=(0, 0, 0, 0),
        )
        self.clear_anatomy_button = pn.widgets.Button(
            name="Clear overlay", button_type="danger", width=110, margin=(0, 0, 0, 0),
        )
        self.compute_anatomy_button.on_click(self._on_compute_anatomy_click)
        self.clear_anatomy_button.on_click(lambda event: self.clear_anatomy_overlay())
        self.anatomy_legend = pn.pane.HTML(self._empty_legend_html(), sizing_mode="stretch_width")
        self.anatomy_locator = pn.pane.HTML("", sizing_mode="stretch_width")
        # Reused across renders (see _compute_anatomy); dropped when the
        # overlay is cleared so an idle session doesn't sit on a canvas.
        self._locator_fig = None
        # Held by whichever thread is drawing into or saving that figure: an
        # overlay compute, or the large save for the enlarged view.
        self._locator_lock = threading.Lock()
        # Hidden until the first overlay is computed; cleared by "Clear overlay".
        # Opens the interactive view of the same three sections (see
        # pixelmap.gui.atlas_explorer). Under the figure, so it shows up with it.
        self.atlas_explorer = AtlasExplorer(
            handler=self._on_explorer_message, sizing_mode="stretch_width",
            margin=(0, 10, 0, 10),
        )
        self.anatomy_locator_section = pn.Column(
            self.anatomy_locator,
            self.atlas_explorer,
            visible=False,
        )

        # Set initial button label based on whether the default atlas is already cached.
        self._refresh_compute_button()

        # IMRO file dropper
        self.imro_file_loader = pn.widgets.FileInput(width=300)
        self.apply_uploaded_imro_button = pn.widgets.Button(
            name="Apply uploaded IMRO file to selection ⬆", button_type="primary", width=250
        )
        self.apply_uploaded_imro_button.on_click(lambda event: self.apply_uploaded_imro())

        # Survey (.txt) overlay widgets
        self.survey_file_loader = pn.widgets.FileInput(accept=".txt,.tsv", width=300)
        self.apply_survey_button = pn.widgets.Button(
            name="Load survey overlay ⬆", button_type="primary", width=160
        )
        self.apply_survey_button.on_click(lambda event: self.load_survey_file())
        self.clear_survey_button = pn.widgets.Button(
            name="Clear overlay", button_type="default", width=120
        )
        self.clear_survey_button.on_click(lambda event: self.clear_survey_overlay())
        self.survey_vmin_input = pn.widgets.FloatInput(
            name="vmin", value=0.0, step=0.1, width=140, disabled=True
        )
        self.survey_vmax_input = pn.widgets.FloatInput(
            name="vmax", value=1.0, step=0.1, width=140, disabled=True
        )
        self.survey_vmin_input.param.watch(self._on_survey_range_change, "value")
        self.survey_vmax_input.param.watch(self._on_survey_range_change, "value")


    def create_download_buttons(self):
        """Create download buttons as a reactive pane"""
        # This method recreates the buttons when color changes
        self.download_imro_button = pn.widgets.FileDownload(
            callback=self.generate_imro_content,
            filename=f"{self.filename_input.value}.imro",
            button_type=self.download_button_color,
            width=135,
            icon="file-text",
            label=self.download_button_label,
        )

        self.download_pdf_button = pn.widgets.FileDownload(
            callback=self.generate_pdf_content,
            filename=f"{self.filename_input.value}.pdf",
            button_type=self.download_button_color,
            width=135,
            icon="file-type-pdf",
            label=self.download_button_label.replace("IMRO", "PDF"),
        )

        self.download_kilosort_button = pn.widgets.FileDownload(
            callback=self.generate_kilosort_channelmap,
            filename=f"{self.filename_input.value}.json",
            button_type=self.download_button_color,
            width=135,
            icon="file-code",
            label=self.download_button_label.replace("IMRO", "Kilosort"),
        )

        # Every electrode's fields as CSV. Always on offer: it describes the
        # probe as it is, complete selection or not.
        self.download_table_button = pn.widgets.FileDownload(
            callback=self.generate_table_content,
            filename=f"{self.filename_input.value}.csv",
            button_type=self.download_button_color,
            width=135,
            icon="table",
            label="Table ⬇",
        )

        # Two rows of two: four across would overflow the side panel.
        return pn.Column(
            pn.Row(self.download_imro_button, self.download_pdf_button, margin=0),
            pn.Row(self.download_kilosort_button, self.download_table_button, margin=0),
            sizing_mode="stretch_width",
            margin=(0, 0, 0, 20),
        )

    @pn.depends('download_button_color', 'download_button_label')
    def get_download_buttons(self):
        """Reactive method that recreates buttons when color changes"""
        return self.create_download_buttons()

    _SELECTION_TOOL_DOCS = (
        (
            "selector.png",
            "Select",
            ("Selects every available (grey) electrode inside the box. "
             "Electrodes already blocked (black) are skipped."),
        ),
        (
            "deselector.png",
            "Deselect",
            ("Deselects every selected (red) electrode inside the box, freeing "
             "the electrodes they were blocking."),
        ),
        (
            "zigzag_selector.png",
            "Zigzag-select",
            ("Selects only the electrodes of a fixed checkerboard pattern inside "
             "the box (every other site on 1.0; the 0, 3, 4, 7… pattern on 2.0), "
             "for sparse coverage over a longer stretch of shank."),
        ),
        (
            "interleaved_selector.png",
            "Interleaved-select",
            ("Selects only every other <i>pair</i> of rows inside the box "
             "(sites 0, 1, 4, 5, 8, 9…), for two-column coverage at half density."),
        ),
        (
            "dependent_deselector.png",
            "Deselect dependents",
            ("Frees up blocked electrodes. Drag over <b>black (unavailable)</b> "
             "electrodes you wish you could select: PixelMap looks up which "
             "<font color='#c00000'><b>red</b></font> electrodes are blocking "
             "them through shared readout lines / ADCs, and deselects "
             "<i>those</i>: the red ones, wherever they sit on the probe. "
             "The black electrodes inside your box turn grey and become "
             "selectable."),
        ),
        (
            "zigzag_dependent_deselector.png",
            "Zigzag-deselect dependents",
            ("Frees only the fixed zigzag-pattern black electrodes inside the box "
             "by deselecting the red electrodes blocking them, wherever they "
             "sit (inside or outside the box). Only zigzag-pattern red "
             "electrodes can be blockers, so the complementary non-zigzag "
             "sites stay selected. Selects nothing; use Zigzag-select next "
             "to select the freed sites."),
        ),
    )

    def _selection_tools_help_html(self) -> str:
        """In-GUI reference for the six drag-box tools in the plot toolbar.

        Most users never open the online docs, so the tools — "deselect
        dependents" above all, whose target is *outside* the box you drag —
        are explained here, right next to the plot.
        """
        rows = []
        for icon, name, description in self._SELECTION_TOOL_DOCS:
            src = _asset_data_uri(icon)
            rows.append(
                '<tr>'
                '<td style="width: 34px; vertical-align: top; padding: 4px 6px 4px 0;">'
                f'<img src="{src}" style="width: 28px; height: 28px; display: block;">'
                "</td>"
                '<td style="vertical-align: top; padding: 4px 0;">'
                f"<b>{name}</b><br>{description}"
                "</td></tr>"
            )
        return (
            '<div style="font-size: 13px; line-height: 1.4; text-align: justify;">'
            "Click any electrode to toggle it on or off. To edit many at once, "
            "pick one of the six drag-box tools in the toolbar to the right of "
            "the probe plot (only one is active at a time) and drag a rectangle "
            "over the probe:<br>"
            '<table style="border-collapse: collapse; margin: 6px 0;">'
            + "".join(rows) +
            "</table>"
            "<b>Electrodes selection order.</b> Within one box, electrodes are "
            "processed in ascending order of shank, then of electrode ID "
            "(i.e. starting from the <b>bottom of the leftmost shank</b> and "
            "working up).<br><br>"
            "<b>Ctrl/⌘+Z</b> undoes a whole drag as one step; "
            "<b>Ctrl/⌘+Shift+Z</b> redoes it."
            "</div>"
        )

    def create_layout(self):
        """Create the main Panel layout"""

        # Counter and Downloader (fixed on the right)
        right_column = pn.Column(
            self.undo_keyboard_pane,
            pn.Column(
                self.electrode_counter,
                pn.Row(self.undo_button, self.redo_button, align="center", margin=(0, 0, 0, 0)),
                self.clear_button,
                margin=(0, 0, -10, 20),
            ),
            pn.pane.Markdown("## Export IMRO table", margin=(10, 0, -5, 30)),
            self.filename_input,
            self.get_download_buttons,

            pn.pane.Markdown("## Share this layout", margin=(15, 0, -5, 30)),
            pn.Column(
                self.share_link_trigger,  # hidden; JS watches its value to copy to clipboard
                self.share_link_button,
                self.share_link_output,
                margin=(0, 0, 0, 10),
                sizing_mode="stretch_width",
            ),

            pn.pane.Markdown("## Anatomical overlay", margin=(15, 0, -5, 30)),
            self.anatomy_locator_section,
            self.anatomy_legend,

            pn.pane.Markdown("## PixelMap [documentation](https://pixelmap-neuropixels.readthedocs.io/en/latest/)", margin=(10, 0, -5, 10)),
            pn.pane.HTML("""
            <div style="font-size: 13px; line-height: 1.4; text-align: justify;">
            <b>Neuropixels hardware Constraints:</b><br>
            Neuropixels probes feature more physical sites (electrodes) than can be recorded from simultaneously. Due to real-estate constraints, several sites share single readout lines <a href = https://www.neuropixels.org/support>hardwired</a> to specific analogue-to-digital converters (ADCs) in the probe's head. Therefore selecting one site for recording makes others unavailable.
            PixelMap visualizes these constraints in real time: when you select channels, they turn <font color="#c00000"><b>red</b></font>, and those that become unavailable because they share the same lines or ADCs turn <b>black</b>.<br><br>

            <b>You can mix and match four selection methods:</b><br>
            • <b>Presets:</b> Pre-configured channelmaps that respect wiring constraints<br>
            • <b>Textual selection:</b> Type electrode ranges (e.g., "1-10,20-25") to add to the current selection<br>
            • <b>Interactive:</b> Click electrodes directly or drag boxes (selection, deselection, zigzag/interleaved selection, "deselect dependents", or "zigzag-deselect dependents") to manually select multiple sites<br>
            • <b>Selection from pre-existing IMRO file</b>: you can pre-load an IMRO file as a starting point before doing any of the above.<br><br>

            Once you reach the <b>target number of electrodes</b> for the selected probe type (384 or 1536), you can <b>download your channelmap</b> as an IMRO file alongside a PDF rendering to easily remember what your channelmap looks like. Use this IMRO file in SpikeGLX to record from the selected channels, and then use the Kilosort .json file to spikesort your data accordingly.<br><br>
            </div>
            """),

            pn.pane.Markdown("## Selection tools", margin=(10, 0, -5, 10)),
            pn.pane.HTML(self._selection_tools_help_html()),

            styles={
                "position": "sticky",
                "top": "0px",
                "height": "100vh",
                "overflow-y": "auto",
                "background": "white",
                "border-left": "1px solid #ddd",
            },
            width=350,
            scroll=False,
        )

        # Everything in the anatomy panel between the atlas dropdown and the
        # Compute button. Shown only while an overlay is up (see
        # _set_anatomy_overlay_active): until then the panel is just
        # "pick an atlas, compute".
        # "Move probe tip to...": part of the pose section, so it comes and
        # goes with it.
        self.region_search_section = pn.Column(
            pn.Row(self.region_search_title, self.region_search_hint, margin=(0, 0)),
            self.region_search_input,
            self.region_results,
            self.region_search_status,
            sizing_mode="stretch_width", margin=(0, 0),
            styles={"max-height": "none"},
        )
        self.anatomy_pose_section = pn.Column(
            self.coord_mode_input,
            pn.Row(self.tip_ap_input, self.tip_ml_input, self.tip_dv_input, sizing_mode="stretch_width"),
            pn.Row(self.entry_ap_input, self.entry_ml_input, self.tip_depth_input, sizing_mode="stretch_width"),
            pn.Row(self.pitch_input, self.yaw_input, self.shank_orientation_input, sizing_mode="stretch_width"),
            pn.Row(self.bregma_relative_toggle, self.bregma_hint, margin=(0, 0)),
            pn.Row(self.bregma_ap_input, self.bregma_ml_input, self.bregma_dv_input, sizing_mode="stretch_width"),
            self.region_search_section,
            pn.Row(self.atlas_transform_title, self.atlas_transform_hint, margin=(0, 0)),
            pn.Row(self.dv_squish_input, self.ap_squish_input, self.ml_squish_input,
                   self.tilt_input, sizing_mode="stretch_width"),
            visible=self._anatomy_overlay_active,
            sizing_mode="stretch_width", margin=(0, 0),
            styles={"max-height": "none"},
        )
        self.clear_anatomy_button.visible = self._anatomy_overlay_active
        # The atlas explorer covers the window, this panel included, so it
        # shows a copy of these controls: built from them, so the same fields
        # in the same layout, and tied to them, so either can be used. The
        # atlas dropdown and the Compute / Clear buttons are not part of this
        # section, and have no place in the explorer.
        self.atlas_explorer.controls = mirror(self.anatomy_pose_section)

        # Controls panel (fixed on left)
        left_column = pn.Column(
            pn.pane.HTML(
                (
                    f"<div style='width: 100%; text-align: center; padding: 12px; box-sizing: border-box;'>"
                    f"<strong>See project (v{__version__}) at:"
                    "<br><a href='https://github.com/m-beau/pixelmap' "
                    "target='_blank'>github.com/m-beau/pixelmap</a></strong>"
                    "<br><span style='font-size: 1.0em;'>If you find PixelMap helpful and want to see it <br>improved in the future, <b style='color: red;'>you can help us by "
                    "<br>adding a star ⭐ to the <a href='https://github.com/m-beau/pixelmap' "
                    "target='_blank'>repo</a> and citing the <a href='https://joss.theoj.org/papers/10.21105/joss.11008' "
                    "target='_blank'>paper</a> 😊</b></span>"
                    "<br><span style='font-size: 1.0em;'>Other projects you may find useful: "
                    "<a href='https://github.com/m-beau/cachecache' target='_blank'>cachecache</a>, "
                    "<a href='https://github.com/m-beau/mplify' target='_blank'>mplify</a></span></div>"
                ),
                sizing_mode="stretch_width",
                margin=(0, 0, 0, 0),
            ),
            pn.Column(
                pn.pane.Markdown("## Probe and recording metadata", margin=(-5, 0, 0, 10)),
                pn.pane.Markdown(
                    "(see <a href='https://billkarsh.github.io/SpikeGLX/help/imroTables' target='_blank'>SpikeGLX IMRO table anatomy</a>)",
                    margin=(-15, 0, -5, 10),
                ),
                self.probe_type_selector,
                pn.Row(
                    self.probe_subtype_selector,
                    self.reference_selector_widget,
                    self._subtype_js_pane,
                    sizing_mode="stretch_width",
                ),
                self.legacy_imro_mode_checkbox,
                self.gain_settings_section,
                styles={"background": "#e6e6e6", "padding": "10px", "border-radius": "5px"},
                margin=(0, 5, 0, 5),
            ),
            pn.pane.Markdown("## Preset Selection", margin=(10, 0, -5, 10)),
            self.preset_selector,
            self.apply_button,
            pn.pane.Markdown("## Textual Selection", margin=(10, 0, -5, 10)),
            self.shank_selector_widget,
            self.electrode_input,
            self.apply_input_button,
            pn.pane.Markdown("## Selection from IMRO file", margin=(10, 0, -5, 10)),
            self.imro_file_loader,
            # pn.Spacer(height=30),
            self.apply_uploaded_imro_button,
            pn.Column(
                pn.pane.Markdown("## Survey overlay ⚡", margin=(-5, 0, 0, 0)),
                self.survey_file_loader,
                pn.Row(self.apply_survey_button, self.clear_survey_button),
                pn.Row(self.survey_vmin_input, self.survey_vmax_input),
                styles={"background": "#e6e6e6", "padding": "10px", "border-radius": "5px"},
                margin=(10, 5, 0, 5),
                sizing_mode="stretch_width",
            ),
            pn.Column(
                pn.pane.Markdown("## Anatomical overlay 🧠", margin=(-5, 0, 0, 0)),
                self.atlas_name_input,
                self.anatomy_pose_section,
                pn.Row(self.compute_anatomy_button, self.clear_anatomy_button,
                       sizing_mode="stretch_width", styles={"gap": "6px"}),
                # Panel caps a Column at max-height: 100% — here the viewport-
                # tall sidebar — and this box is taller than that, so its last
                # rows spilled out below the grey background.
                styles={"background": "#e6e6e6", "padding": "10px", "border-radius": "5px",
                        "max-height": "none"},
                margin=(10, 5, 10, 5),
                sizing_mode="stretch_width",
            ),
            styles={
                "position": "fixed",
                "top": "0px",
                "left": "0px",
                "height": "100vh",
                "overflow-y": "auto",  # Allow scrolling within controls if needed
                "z-index": "1000",
                "background": "white",
                "border-right": "1px solid #ddd",
            },
            width=370,
            scroll=False,
        )

        # JS that auto-scrolls the probe container to the bottom on load
        # so the probe tips are visible first, with the base above (scroll up to see).
        scroll_to_bottom_pane = pn.pane.HTML(
            """
            <script>
            (function() {
              function scrollProbeToBottom() {
                var container = document.querySelector('.probe-plot-container');
                if (container) {
                  container.scrollTop = container.scrollHeight;
                } else {
                  setTimeout(scrollProbeToBottom, 100);
                }
              }
              if (document.readyState === 'complete') {
                scrollProbeToBottom();
              } else {
                window.addEventListener('load', scrollProbeToBottom);
              }
            })();
            </script>
            """,
            width=0,
            height=0,
            margin=0,
        )

        # Central plot container: fills remaining width between the two side columns,
        # height locked to the browser viewport. The probe figure is taller than 100vh
        # so it is cropped vertically (scrollable) with the tip visible at the bottom.
        central_plot_container = pn.Column(
            scroll_to_bottom_pane,
            self.plot_pane,
            sizing_mode="stretch_width",
            min_width=300,
            css_classes=["probe-plot-container"],
            styles={
                "height": "100vh",
                "overflow-y": "auto",
                "overflow-x": "auto",
            },
            scroll=False,
        )

        layout = pn.Row(
            left_column,
            pn.Spacer(width=370),  # Spacer for fixed controls panel on left
            central_plot_container,
            right_column,
            sizing_mode="stretch_width",
        )

        return layout

    ################################
    ##### Probe version update #####
    ################################

    def clear_bokeh_data(self):

        # Clean up old plot resources before creating new ones
        if hasattr(self, 'plot') and self.plot is not None:
            # Clear all renderers and tools to prevent memory accumulation
            self.plot.renderers.clear()
            self.plot.toolbar.tools.clear()

        if hasattr(self, 'electrode_source') and self.electrode_source is not None:
            # Clear data source
            self.electrode_source.data.clear()

        if hasattr(self, 'tool_state_source') and self.tool_state_source is not None:
            # Clear tool state source
            self.tool_state_source.data.clear()

    @param.depends("probe_type", watch=True)
    def on_probe_type_change(self):
        """
        Handle probe type changes, which require to reset the whole plot.
        Param module monitors value changes of probe_type.
        """
        # Drop any loaded survey overlay — electrode IDs don't transfer
        # across probe types and positions_df is about to be reloaded.
        self.survey_values = None
        if hasattr(self, "survey_vmin_input"):
            self._set_survey_range_inputs(None, None, enabled=False)

        self.clear_anatomy_overlay()
        self.clear_bokeh_data()
        self.load_probe_data()
        self.setup_bokeh_plot()
        self.update_electrode_counter()
        self.update_filename(reset=True)

        # Update the plot pane
        # ("object" attr of plot_pane is the bokeh plot self.plot)
        if hasattr(self, "plot_pane"):
            self.plot_pane.object = self.plot

    @param.depends("probe_subtype", watch=True)
    def on_probe_subtype_change(self):
        """
        Handle probe subtype changes - update reference_id objects based on REF_ELECTRODES mapping.
        Param module monitors value changes of probe_subtype.
        """
        # Update reference_id parameter objects based on the new probe_subtype's IMRO format
        imro_fmt = PROBE_FEATURES[self.probe_subtype]["IMRO_format"]
        self.param.reference_id.objects = list(REF_ELECTRODES[imro_fmt].keys())

        # Set reference_id to the first available option if current selection is not available
        if self.reference_id not in self.param.reference_id.objects:
            self.reference_id = self.param.reference_id.objects[0]

        self._update_gain_section_visibility()

    def _update_gain_section_visibility(self):
        """Show the gain / hardware-filter inputs only when the IMRO table stores them.

        Keyed on the part number's IMRO format, not on the probe group: NHP,
        UHD and Opto probes run on the 1.0 ASIC and write 1.0-format tables,
        so they need these inputs as much as a standard 1.0 does. 2.0 and
        later have fixed gains, and their tables have no field for them.
        """
        if not hasattr(self, "gain_settings_section"):
            return  # probe data is loaded before the widgets exist
        imro_fmt = PROBE_FEATURES[self.probe_subtype]["IMRO_format"]
        self.gain_settings_section.visible = imro_fmt in IMRO_FORMATS_WITH_GAINS

    def update_electrode_counter(self):
        """Update status information"""
        n_selected = len(self.electrodes.selected)
        # n_unavailable = len(self.electrodes.unavailable)
        max_allowed = self.electrodes.n_maximum_electrodes
        # n_remaining = max_allowed - n_selected

        # Update electrode counter
        if n_selected < max_allowed:
            counter_html = f"""
            <div style="background: #f0f8ff; border: 2px solid #4a90e2; border-radius: 8px;
                        padding: 12px; text-align: center; font-size: 16px; font-weight: bold;
                        color: #AA4A44;">
                Selected Electrodes: {n_selected}/{max_allowed}
            </div>
            """
            self.download_button_color = 'default'
            self.download_button_label = "Select..."
        else:
            counter_html = f"""
            <div style="background: #f0f8ff; border: 2px solid #4a90e2; border-radius: 8px;
                        padding: 12px; text-align: center; font-size: 16px; font-weight: bold;
                        color: #008000;">
                Selected Electrodes: {n_selected}/{max_allowed}<br>
                Ready for IMRO file generation!
            </div>
            """
            self.download_button_color = 'success'
            self.download_button_label = "IMRO ⬇"

        self.electrode_counter.object = counter_html


## App creation utilities
def _extract_cfg_from_session_args() -> str | None:
    """Pull the ``cfg`` query param out of pn.state.session_args, if any."""
    try:
        args = pn.state.session_args or {}
    except Exception:  # noqa: BLE001 - no session args outside a server session
        return None
    raw = args.get(url_share.QUERY_PARAM)
    if not raw:
        return None
    # session_args values come back as lists of bytes; take the first entry.
    value = raw[0] if isinstance(raw, list) else raw
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    return value or None


def _release_dead_session_views(session_context):
    """Drop every ``pn.state._views`` entry still pointing at a dead session.

    Works around a Panel bug (1.7.5 through at least 1.9.4) that leaked every
    closed session in production.  Panel registers the per-session
    ``NotificationArea`` in ``state._views``, a plain dict holding
    ``(view, root, doc, comm)``, and only removes it from the notification
    area's ``_server_destroy`` -- which Panel reaches through
    ``state._notifications[doc]``.  But Panel's ``Document.destroy`` override
    deletes ``state._notifications[doc]`` first, and Bokeh destroys the
    document *before* running session-destroyed callbacks, so that hook never
    fires.  The orphaned entry pins the dead Document and, through its models'
    callbacks, this session's whole ``ChannelmapGUI`` (~90k ``Electrode``
    objects of wiring maps).  RSS climbed to ~3.4 GB and the container was
    OOM-killed.

    Order-independent with Panel's own hooks: they skip refs already gone.
    """
    doc = getattr(session_context, "_document", None)
    if doc is None:
        return
    for ref, (view, root, view_doc, _comm) in list(pn.state._views.items()):
        if view_doc is not doc:
            continue
        try:
            view._cleanup(root)
        except Exception as exc:  # noqa: BLE001 - a failed cleanup must not keep the session pinned
            print(f"View cleanup failed for {type(view).__name__}: {exc}")
        pn.state._views.pop(ref, None)


def create_app():
    """Create and configure the Panel app"""
    # Re-arm the extensions for *this* session. Panel keys `config` on the
    # current document, so the module-level `pn.extension` above only ever
    # configured whatever happened to trigger the import, so each session arms
    # its own. Must stay inside the app factory.
    # `exception_handler` is per-session for the same reason: it turns any
    # callback error into a toast + webhook report instead of a re-raise.
    pn.extension(
        *PANEL_EXTENSIONS,
        notifications=True,
        exception_handler=error_reporting.session_exception_handler,
    )
    error_reporting.install_loop_handler()

    try:
        gui = ChannelmapGUI()
    except Exception as exc:  # noqa: BLE001 - any startup failure gets an error page
        # Show the visitor something instead of a blank page.
        error_reporting.report_error(exc, context="session startup", notify_user=False)
        return pn.pane.Alert(
            "PixelMap failed to start. Please reload the page; if this keeps "
            "happening, report it at https://github.com/m-beau/pixelmap/issues.",
            alert_type="danger",
        )

    cfg = _extract_cfg_from_session_args()
    if cfg:
        try:
            applied = gui.apply_url_state(cfg)
            if not applied:
                print("Ignored invalid or unsupported ?cfg= share link.")
        except Exception as e:  # noqa: BLE001 - a bad share link must not break app start
            print(f"Failed to apply shared layout from URL: {e}")

    analytics_tracker = AnalyticsSessionTracker()
    layout = gui.create_layout()

    # Update status initially
    gui.update_electrode_counter()

    if pn.state.curdoc:
        pn.state.curdoc.on_session_destroyed(analytics_tracker.handle_session_destroyed)
        pn.state.curdoc.on_session_destroyed(_release_dead_session_views)

    app_layout = pn.Column(analytics_tracker.cookie_bridge, layout, margin=0)
    app_layout._analytics_tracker = analytics_tracker
    return app_layout
