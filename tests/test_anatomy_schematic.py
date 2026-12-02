"""Tests for the locator schematic (brain slice + colored regions + probe).

As elsewhere in the anatomy tests, we patch BrainGlobeAtlas with a tiny fake
atlas so nothing is downloaded.
"""

from __future__ import annotations

import gc
import weakref
from typing import ClassVar

import numpy as np
import pytest

from pixelmap.anatomy import atlas as atlas_module
from pixelmap.anatomy import schematic as schematic_module
from pixelmap.anatomy.schematic import render_locator
from pixelmap.anatomy.transform import ProbePlacement


class _FakeAtlas:
    """Fake atlas: left half (ML 1-4) region 1, right half (ML 5-8) region 2."""

    def __init__(self, name: str, **_kwargs):
        self.name = name
        self.orientation = "asr"
        self.resolution = (25.0, 25.0, 25.0)  # (AP, DV, ML) µm/voxel
        ann = np.zeros((8, 6, 10), dtype=np.int32)  # (AP, DV, ML)
        ann[1:7, 1:5, 1:5] = 1
        ann[1:7, 1:5, 5:9] = 2
        self.annotation = ann
        self.structures = {
            1: {"acronym": "L", "name": "Left", "rgb_triplet": [200, 0, 0]},
            2: {"acronym": "R", "name": "Right", "rgb_triplet": [0, 0, 200]},
        }


@pytest.fixture(autouse=True)
def _reset_caches():
    # ``schematic._atlas_data`` is deliberately uncached now (it used to pin a
    # fourth set of annotation volumes), so there is nothing to clear for it.
    atlas_module.release_atlas_memory()
    atlas_module.get_atlas.cache_clear()
    atlas_module.canonical_annotation.cache_clear()
    yield
    atlas_module.release_atlas_memory()
    atlas_module.get_atlas.cache_clear()
    atlas_module.canonical_annotation.cache_clear()


@pytest.fixture
def fake_brainglobe(monkeypatch):
    monkeypatch.setattr(atlas_module, "BrainGlobeAtlas", _FakeAtlas)
    yield


def _render(shank_positions=None):
    return render_locator(
        "fake",
        placement=ProbePlacement((100.0, 100.0, 75.0)),  # ap_idx=4, ml_idx=4 → inside the blob
        shank_positions=shank_positions or {0: 0.0, 1: 50.0},
        y_range=(0.0, 80.0),
    )


def test_render_has_three_slices_plus_legend_with_a_probe_per_shank(fake_brainglobe):
    fig = _render()
    assert len(fig.axes) == 4                    # 3 slices + 1 legend panel
    for ax in fig.axes[:3]:                       # sagittal, coronal, horizontal
        assert len(ax.get_lines()) >= 2          # one Line2D per shank
        assert len(ax.images) >= 1               # region fill (+ outline) layer


def test_bregma_dot_adds_one_marker_per_slice(fake_brainglobe):
    common = {"placement": ProbePlacement((100.0, 100.0, 75.0)),
              "shank_positions": {0: 0.0}, "y_range": (0.0, 80.0)}
    without = render_locator("fake", **common)
    with_bregma = render_locator("fake", bregma_um=(100.0, 100.0, 50.0), **common)
    for a_no, a_yes in zip(without.axes[:3], with_bregma.axes[:3]):
        assert len(a_yes.get_lines()) == len(a_no.get_lines()) + 1


def test_insertion_point_adds_a_marker_and_a_path_per_slice(fake_brainglobe):
    common = {"placement": ProbePlacement((100.0, 100.0, 75.0)),
              "shank_positions": {0: 0.0}, "y_range": (0.0, 80.0)}
    without = render_locator("fake", **common)
    with_entry = render_locator("fake", entry_um=(100.0, 100.0, 10.0), **common)
    for a_no, a_yes in zip(without.axes[:3], with_entry.axes[:3]):
        assert len(a_yes.get_lines()) == len(a_no.get_lines()) + 2  # diamond + dashed path
    labels = [t.get_text() for t in with_entry.axes[3].get_legend().get_texts()]
    assert "insertion point" in labels


def test_region_fill_uses_atlas_colors(fake_brainglobe):
    atlas = _FakeAtlas("fake")
    label_img = np.array([[0, 1, 2]], dtype=np.int32)
    rgba = schematic_module._region_fill_rgba(label_img, atlas)
    assert tuple(rgba[0, 0]) == (0.0, 0.0, 0.0, 0.0)         # outside → transparent
    np.testing.assert_allclose(rgba[0, 1, :3], (200 / 255, 0, 0))  # region 1 red
    np.testing.assert_allclose(rgba[0, 2, :3], (0, 0, 200 / 255))  # region 2 blue
    assert rgba[0, 1, 3] > 0 and rgba[0, 2, 3] > 0


def _region_fill_rgba_reference(label_img, atlas):
    """The original one-mask-per-region implementation, kept as an oracle."""
    rgba = np.zeros((*label_img.shape, 4), dtype=float)
    for region_id in np.unique(label_img):
        if region_id == 0:
            continue
        r, g, b = schematic_module._region_rgb(atlas, int(region_id))
        mask = label_img == region_id
        rgba[mask, :3] = (r / 255.0, g / 255.0, b / 255.0)
        rgba[mask, 3] = schematic_module._REGION_ALPHA
    return rgba


class TestRegionFillMatchesThePerRegionLoop:
    """The fill is vectorised: it used to build one full-slice mask per region,
    which was 2.4 s of every 3.5 s live update on allen_mouse_10um."""

    def test_unknown_region_ids_fall_back_to_gray(self, fake_brainglobe):
        atlas = _FakeAtlas("fake")
        rgba = schematic_module._region_fill_rgba(np.array([[0, 99]], dtype=np.int32), atlas)
        np.testing.assert_allclose(rgba[0, 1, :3], (200 / 255,) * 3)
        assert rgba[0, 1, 3] == schematic_module._REGION_ALPHA

    def test_an_all_outside_slice_is_fully_transparent(self, fake_brainglobe):
        rgba = schematic_module._region_fill_rgba(np.zeros((3, 4), dtype=np.int32),
                                                  _FakeAtlas("fake"))
        assert rgba.shape == (3, 4, 4)
        assert not rgba.any()

    def test_an_empty_slice_gives_an_empty_image(self, fake_brainglobe):
        rgba = schematic_module._region_fill_rgba(np.zeros((0, 5), dtype=np.int32),
                                                  _FakeAtlas("fake"))
        assert rgba.shape == (0, 5, 4)

    @pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.int64, np.uint16])
    def test_many_regions_match_the_reference(self, fake_brainglobe, dtype):
        atlas = _FakeAtlas("fake")
        rng = np.random.default_rng(0)
        ids = np.array([0, 1, 2, 7, 500, 60_000], dtype=dtype)  # 7, 500, 60k: unknown
        label_img = rng.choice(ids, size=(40, 30)).astype(dtype)
        atlas.structures = {
            **atlas.structures,
            500: {"acronym": "X", "name": "X", "rgb_triplet": [10, 20, 30]},
        }
        np.testing.assert_array_equal(
            schematic_module._region_fill_rgba(label_img, atlas),
            _region_fill_rgba_reference(label_img, atlas),
        )


def test_outline_marks_region_boundaries(fake_brainglobe):
    label_img = np.array([[1, 1, 2, 2]], dtype=np.int32)
    outline = schematic_module._outline_rgba(label_img)
    # The 1↔2 transition (column 1) should be marked; uniform interior not.
    assert outline[0, 1, 3] > 0
    assert outline[0, 0, 3] == 0


def test_falls_back_to_silhouette_when_tip_outside_volume(fake_brainglobe):
    fig = render_locator(
        "fake",
        placement=ProbePlacement((1e6, 1e6, 1e6)),  # clamps to an edge slice with no brain
        shank_positions={0: 0.0},
        y_range=(0.0, 80.0),
    )
    assert len(fig.axes) == 4  # 3 slices + legend; renders without crashing



class _LoadTrackingAtlas:
    """Fake atlas whose annotation arrays are individually weak-referenced.

    Liveness is tracked on the *array*, not on the atlas object: a cache that
    stores the array directly keeps it alive even after the owning atlas has
    dropped its own reference, and that is exactly the failure mode being
    guarded against.
    """

    alive: ClassVar[list] = []  # weakrefs to every annotation array ever materialised

    def __init__(self, name: str, **_kwargs):
        self.name = name
        self.orientation = "asr"
        self.resolution = (25.0, 25.0, 25.0)
        self.shape = (8, 6, 10)
        self.structures = {
            1: {"acronym": "L", "name": "Left", "rgb_triplet": [200, 0, 0]},
            2: {"acronym": "R", "name": "Right", "rgb_triplet": [0, 0, 200]},
        }
        self._annotation = None

    @property
    def annotation(self):
        if self._annotation is None:
            ann = np.zeros((8, 6, 10), dtype=np.int32)
            ann[1:7, 1:5, 1:5] = 1
            ann[1:7, 1:5, 5:9] = 2
            type(self).alive.append(weakref.ref(ann))
            self._annotation = ann
        return self._annotation

    @classmethod
    def live_annotations(cls) -> int:
        gc.collect()
        return sum(ref() is not None for ref in cls.alive)


def test_rendering_many_atlases_keeps_one_annotation_resident(monkeypatch):
    """The locator must not build an atlas cache of its own.

    ``_atlas_data`` used to be an ``lru_cache(maxsize=4)`` holding
    ``(atlas, annotation, resolution)``. Keyed and evicted independently of the
    caches in :mod:`pixelmap.anatomy.atlas`, it pinned up to four more
    annotation volumes — hundreds of MB apiece — which is part of why the
    server's RSS climbed monotonically as a user browsed atlases. Note it held
    the *array*, so releasing the atlas object would not have freed it.
    """
    monkeypatch.setattr(atlas_module, "BrainGlobeAtlas", _LoadTrackingAtlas)
    monkeypatch.setattr(_LoadTrackingAtlas, "alive", [])

    for i in range(12):  # three times the old cache bound
        render_locator(
            f"atlas_{i}",
            placement=ProbePlacement((100.0, 100.0, 75.0)),
            shank_positions={0: 0.0},
            y_range=(0.0, 80.0),
        )
        live = _LoadTrackingAtlas.live_annotations()
        assert live == 1, (
            f"{live} annotation volumes still in RAM after rendering atlas_{i}; "
            "exactly 1 is allowed"
        )


class TestSilhouetteIsOnlyBuiltWhenNeeded:
    """The whole-brain silhouette is the one thing here that reads every voxel.

    It is the fallback for a tip outside the volume, so on the normal path —
    tip in the brain, three real slices to draw — it must never be built. It
    used to be computed unconditionally (``inside = ann > 0``), which cost a
    full-size bool array on every single render: 1.2 GB for a 10 µm atlas.
    """

    @staticmethod
    def _count_projections(monkeypatch) -> list[int]:
        from pixelmap.anatomy.volume import CanonicalVolume

        calls = [0]
        original = CanonicalVolume.projections

        def counted(self):
            calls[0] += 1
            return original(self)

        monkeypatch.setattr(CanonicalVolume, "projections", counted)
        return calls

    def test_tip_inside_the_volume_never_builds_it(self, fake_brainglobe, monkeypatch):
        calls = self._count_projections(monkeypatch)
        _render()
        assert calls[0] == 0, "silhouette was built even though every view had a slice"

    def test_tip_outside_the_volume_falls_back_to_it(self, fake_brainglobe, monkeypatch):
        calls = self._count_projections(monkeypatch)
        # Far outside the 8x6x10-voxel fake brain.
        render_locator(
            "fake",
            placement=ProbePlacement((50_000.0, 50_000.0, 50_000.0)),
            shank_positions={0: 0.0},
            y_range=(0.0, 80.0),
        )
        assert calls[0] > 0, "no slice to draw, but the silhouette was never built"


class TestFigureReuse:
    """``render_locator`` must be able to draw into a caller-owned figure.

    Building a ``Figure`` per render — with its Agg canvas and renderer — cost
    3.1 MB of unreturned RSS per call in the container, more than the atlas read
    it wraps, and the overlay re-renders on every pose edit.
    """

    def test_passing_a_figure_draws_into_it(self, fake_brainglobe):
        first = _render()
        second = render_locator(
            "fake",
            placement=ProbePlacement((100.0, 100.0, 75.0)),
            shank_positions={0: 0.0, 1: 50.0},
            y_range=(0.0, 80.0),
            fig=first,
        )
        assert second is first, "render_locator built a new figure instead of reusing"

    def test_reuse_does_not_accumulate_axes(self, fake_brainglobe):
        """Without a clear, every render would stack another set of axes on."""
        fig = _render()
        n_axes = len(fig.axes)
        for _ in range(5):
            fig = render_locator(
                "fake",
                placement=ProbePlacement((100.0, 100.0, 75.0)),
                shank_positions={0: 0.0, 1: 50.0},
                y_range=(0.0, 80.0),
                fig=fig,
            )
        assert len(fig.axes) == n_axes, (
            f"{len(fig.axes)} axes after 6 renders, expected {n_axes} — the "
            "figure is not being cleared between renders"
        )

    def test_omitting_the_figure_still_builds_a_fresh_one(self, fake_brainglobe):
        assert _render() is not _render()


class TestWarpedViewsAreTrueSections:
    """With squish/tilt each view is the section of the *warped* brain.

    Regression: the coronal and horizontal views drew an unwarped atlas slice
    (the AP tilt is out of their plane), so away from bregma the insertion
    point floated deep inside the drawn brain.
    """

    @pytest.fixture
    def wedge(self, monkeypatch):
        """A brain filling DV >= 20 voxels: flat surface at 500 µm, 25 µm voxels."""
        from pixelmap.anatomy import atlas as atlas_module

        ann = np.zeros((80, 80, 80), dtype=np.uint32)
        ann[:, 20:, :] = 1

        class _Atlas:
            def __init__(self, name, **_kw):
                self.name, self.orientation = name, "asr"
                self.resolution = (25.0, 25.0, 25.0)
                self.annotation = ann
                self.structures = {1: {"acronym": "A", "name": "A", "rgb_triplet": [1, 2, 3]}}

        for clear in (atlas_module.release_atlas_memory, atlas_module.get_atlas.cache_clear,
                      atlas_module.canonical_annotation.cache_clear):
            clear()
        monkeypatch.setattr(atlas_module, "BrainGlobeAtlas", _Atlas)
        yield ann
        for clear in (atlas_module.release_atlas_memory, atlas_module.get_atlas.cache_clear,
                      atlas_module.canonical_annotation.cache_clear):
            clear()

    BREGMA = (500.0, 1000.0, 500.0)

    def _surface_dv(self, label_img, y_um):
        """DV of the topmost labelled pixel in the middle column."""
        col = label_img[:, label_img.shape[1] // 2]
        return y_um[np.flatnonzero(col)[0]]

    def test_coronal_section_follows_the_tilt_away_from_bregma(self, wedge):
        from pixelmap.anatomy.schematic import _warped_slice, canonical_annotation
        from pixelmap.anatomy.transform import AtlasWarp

        ann, res = canonical_annotation("wedge")
        warp = AtlasWarp(self.BREGMA, tilt_deg=15.0)
        for ap in (500.0, 1500.0):
            label, _x, y_um = _warped_slice(ann, res, warp, 0, ap, 1, 2)
            # A flat surface tilted about bregma is a plane sloping along AP.
            slope = np.tan(np.deg2rad(15.0))
            expected_dv = 500.0 + (ap - 500.0) * slope
            assert self._surface_dv(label, y_um) == pytest.approx(expected_dv, abs=30.0)

    def test_identity_warp_reproduces_the_plain_slice(self, wedge):
        from pixelmap.anatomy.schematic import _warped_slice, canonical_annotation
        from pixelmap.anatomy.transform import AtlasWarp

        ann, res = canonical_annotation("wedge")
        label, *_ = _warped_slice(ann, res, AtlasWarp(self.BREGMA), 0, 1000.0, 1, 2)
        np.testing.assert_array_equal(label, ann[40, :, :])

    def test_oblique_reads_stay_bounded(self, wedge, monkeypatch):
        """A tilted plane must be read as thin boxes, never one thick slab."""
        from pixelmap.anatomy import schematic
        from pixelmap.anatomy.transform import AtlasWarp

        ann, res = schematic.canonical_annotation("wedge")
        monkeypatch.setattr(schematic, "_GATHER_BUDGET", 20_000)
        boxes = []
        original = type(ann).gather

        def _spy(self, ap, dv, ml):
            boxes.append(np.ptp(ap) + 1)
            return original(self, ap, dv, ml)

        monkeypatch.setattr(type(ann), "gather", _spy)
        bounded, *_ = schematic._warped_slice(ann, res, AtlasWarp(self.BREGMA, tilt_deg=15.0), 0, 1500.0, 1, 2)
        assert len(boxes) > 1 and max(boxes) < 20
        monkeypatch.setattr(schematic, "_GATHER_BUDGET", 10**9)
        whole, *_ = schematic._warped_slice(ann, res, AtlasWarp(self.BREGMA, tilt_deg=15.0), 0, 1500.0, 1, 2)
        np.testing.assert_array_equal(bounded, whole)

    def test_insertion_point_sits_on_the_drawn_coronal_surface(self, wedge):
        from pixelmap.anatomy.regions import surface_point_um
        from pixelmap.anatomy.schematic import _warped_slice, canonical_annotation
        from pixelmap.anatomy.transform import AtlasWarp

        ann, res = canonical_annotation("wedge")
        warp = AtlasWarp(self.BREGMA, dv_squish=0.885, tilt_deg=13.0)
        tip = (1500.0, 1000.0, 1300.0)
        entry = surface_point_um(tip, atlas_name="wedge", warp=warp)
        label, _x, y_um = _warped_slice(ann, res, warp, 0, tip[0], 1, 2)
        assert entry[2] == pytest.approx(self._surface_dv(label, y_um), abs=30.0)


class TestBandsMatchTheDrawnBrain:
    """The regions along a shank are those under the shank the locator draws.

    Regression: the locator drew the squished/tilted brain, while the bands on
    the shanks were looked up in the atlas as published — at the same numbers,
    so in a different place. Both now come from one ``ProbePlacement``.
    """

    BREGMA = (500.0, 1000.0, 500.0)
    WARP_KW: ClassVar[dict] = {"ap_squish": 0.95, "dv_squish": 0.885, "tilt_deg": 13.0}

    @pytest.fixture
    def layers(self, monkeypatch):
        """Seven 250 µm DV layers (ids 1–7) under 250 µm of nothing, 25 µm voxels."""
        ann = np.zeros((80, 80, 80), dtype=np.uint32)
        for dv in range(10, 80):
            ann[:, dv, :] = dv // 10

        class _Atlas:
            def __init__(self, name, **_kw):
                self.name, self.orientation = name, "asr"
                self.resolution = (25.0, 25.0, 25.0)
                self.annotation = ann
                self.structures = {
                    i: {"acronym": f"L{i}", "name": f"Layer {i}", "rgb_triplet": [i, i, i]}
                    for i in range(1, 8)
                }

        clears = (atlas_module.release_atlas_memory, atlas_module.get_atlas.cache_clear,
                  atlas_module.canonical_annotation.cache_clear,
                  atlas_module._region_info_from_id.cache_clear)
        for clear in clears:
            clear()
        monkeypatch.setattr(atlas_module, "BrainGlobeAtlas", _Atlas)
        yield ann
        for clear in clears:
            clear()

    def _placement(self, warp=True, **pose):
        from pixelmap.anatomy.transform import AtlasWarp

        return ProbePlacement(
            (1500.0, 1000.0, 1500.0),
            warp=AtlasWarp(self.BREGMA, **self.WARP_KW) if warp else None, **pose)

    @staticmethod
    def _bands(placement):
        from pixelmap.anatomy.visualization import compute_region_bands

        return compute_region_bands(
            shank_positions={0: 0.0}, y_range=(0.0, 1000.0),
            placement=placement, atlas_name="layers", step_um=25.0)

    def test_each_band_is_the_region_drawn_under_the_shank(self, layers):
        from pixelmap.anatomy.schematic import _warped_slice, canonical_annotation

        placement = self._placement()
        ann, res = canonical_annotation("layers")
        # The coronal panel: the section of the warped brain at the tip's AP.
        # A vertical shank lies in that plane, at the tip's ML.
        tip_ap, tip_ml, _ = placement.tip_um
        label, x_um, y_um = _warped_slice(ann, res, placement.warp, 0, tip_ap, 1, 2)
        column = int(np.argmin(np.abs(x_um - tip_ml)))

        compared = 0
        for band in self._bands(placement):
            if band.y_max - band.y_min < 100.0:
                continue  # too thin for its midpoint to be clear of a boundary
            mid = placement.to_stereotaxic([[0.0, (band.y_min + band.y_max) / 2]])[0]
            drawn = label[int(np.argmin(np.abs(y_um - mid[2]))), column]
            assert drawn == band.atlas_id, (band.acronym, band.y_min, band.y_max)
            compared += 1
        assert compared >= 3

    def test_the_warp_changes_the_bands(self, layers):
        """Guards the test above against passing because nothing is warped."""
        def edges(bands):
            return [(b.acronym, b.y_min) for b in bands]

        assert edges(self._bands(self._placement())) != edges(
            self._bands(self._placement(warp=False)))

    def test_shank_ends_are_drawn_where_the_bands_were_read(self, layers):
        """The locator's red lines end at the very points the bands sampled."""
        placement = self._placement(pitch_deg=15.0, yaw_deg=-10.0, shank_orientation_deg=40.0)
        fig = render_locator("layers", placement=placement,
                             shank_positions={0: 0.0, 1: 250.0}, y_range=(0.0, 1000.0))
        ends = placement.to_stereotaxic([[0.0, 0.0], [0.0, 1000.0], [250.0, 0.0], [250.0, 1000.0]])
        # Sagittal panel: x = AP, y = DV. One solid line per shank.
        lines = [ln for ln in fig.axes[0].get_lines() if ln.get_linestyle() == "-"
                 and len(ln.get_xdata()) == 2]
        drawn = np.array([[x, y] for ln in lines for x, y in zip(ln.get_xdata(), ln.get_ydata())])
        np.testing.assert_allclose(drawn, ends[:, [0, 2]])
        # ... and reading the atlas there is reading it under those lines.
        np.testing.assert_allclose(
            placement.warp.from_atlas(placement.to_atlas([[0.0, 0.0], [250.0, 1000.0]])),
            ends[[0, 3]])


class TestLegendCoordinates:
    """The legend can carry the tip and insertion-point coordinates."""

    @property
    def COMMON(self):
        return {"placement": ProbePlacement((100.0, 100.0, 75.0)),
                "shank_positions": {0: 0.0},
                "y_range": (0.0, 80.0)}

    @staticmethod
    def _labels(fig):
        return [t.get_text() for t in fig.axes[3].get_legend().get_texts()]

    def test_plain_labels_without_coordinates(self, fake_brainglobe):
        fig = render_locator("fake", entry_um=(100.0, 100.0, 10.0), **self.COMMON)
        assert self._labels(fig) == ["probe tip", "insertion point"]

    def test_tip_and_insertion_point_coordinates_are_written(self, fake_brainglobe):
        fig = render_locator(
            "fake", entry_um=(100.0, 100.0, 10.0),
            tip_label_um=(-2272.8, 3070.0, 2713.7), entry_label_um=(-2759.4, 3070.0, 1878.2),
            **self.COMMON)
        tip, entry = self._labels(fig)
        assert tip == "probe tip\nAP, ML, DV (µm):\n-2273, 3070, 2714"
        assert entry == "insertion point\nAP, ML, depth along shank (µm):\n-2759, 3070, 1878"

    def test_the_legend_sits_at_the_left_of_its_quadrant(self, fake_brainglobe):
        fig = render_locator("fake", tip_label_um=(1.0, 2.0, 3.0), **self.COMMON)
        assert fig.axes[3].get_legend()._loc == 6  # "center left"


class TestSmoothBorders:
    """Slices are enlarged before they are drawn, so borders are lines, not stairs."""

    def test_a_uniform_region_is_only_enlarged(self):
        labels = np.full((3, 5), 7, dtype=np.int32)
        large = schematic_module._upsample_labels(labels, 4)
        assert large.shape == (12, 20) and (large == 7).all()

    def test_no_label_is_invented(self):
        rng = np.random.default_rng(0)
        labels = rng.choice([0, 3, 40, 1000], size=(9, 11)).astype(np.int32)
        large = schematic_module._upsample_labels(labels, 3)
        assert large.shape == (27, 33)
        assert set(np.unique(large)) <= {0, 3, 40, 1000}
        assert large.dtype == labels.dtype

    def test_a_straight_border_stays_where_it_was(self):
        labels = np.zeros((4, 6), dtype=np.int32)
        labels[:, 3:] = 5
        large = schematic_module._upsample_labels(labels, 4)
        assert (large[:, :12] == 0).all() and (large[:, 12:] == 5).all()

    def test_a_diagonal_border_is_a_line_not_a_staircase(self):
        """Along a 45° border each row of pixels steps by one pixel, not by a voxel."""
        n, factor = 8, 4
        rows, cols = np.indices((n, n))
        labels = np.where(cols > rows, 2, 1).astype(np.int32)
        large = schematic_module._upsample_labels(labels, factor)
        first = (large == 2).argmax(axis=1)[factor:-2 * factor]   # away from the edges
        steps = np.diff(first)
        assert set(steps.tolist()) <= {0, 1, 2}
        assert steps.max() < factor                      # repeating voxels would step by 4
        assert first[-1] - first[0] == pytest.approx(len(first) - 1, abs=2)

    def test_factor_one_is_the_slice_itself(self):
        labels = np.arange(6, dtype=np.int32).reshape(2, 3)
        assert schematic_module._upsample_labels(labels, 1) is labels

    @pytest.mark.parametrize(("shape", "factor"), [
        ((80, 114), 4),        # a 100 µm mouse slice: enlarged as far as allowed
        ((320, 456), 2),       # 25 µm mouse
        ((512, 1024), 1),      # a rat slice already holds a panel's worth of voxels
        ((0, 0), 4),
    ])
    def test_small_slices_are_enlarged_the_most(self, shape, factor):
        assert schematic_module._upsample_factor(shape) == factor
