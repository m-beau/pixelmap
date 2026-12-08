"""The data the atlas explorer is drawn from, and the two replies built on it.

On the ``tiny_atlas`` fixture (``conftest.py``): a 4 × 4 × 4 atlas at 25 µm
whose low-ML half is region 1 (RGT), high-ML half region 2 (LFT), and whose
dorsal-most slab is outside the brain.
"""

from __future__ import annotations

import gzip

import numpy as np
import pytest

from pixelmap.anatomy import atlas as atlas_module
from pixelmap.anatomy import explorer
from pixelmap.anatomy import search as search_module
from pixelmap.anatomy.transform import AtlasWarp, ProbePlacement
from pixelmap.gui import atlas_explorer
from tests.conftest import tiny_annotation

RES = 25.0
#: Region indices of the tiny atlas: its labels 1 and 2, in that order.
RGT, LFT = explorer.FIRST_REGION, explorer.FIRST_REGION + 1


@pytest.fixture(autouse=True)
def _fresh_explorer_caches():
    explorer.region_table.cache_clear()
    explorer._coarse.clear()
    search_module.region_catalog.cache_clear()
    yield
    explorer.region_table.cache_clear()
    explorer._coarse.clear()
    search_module.region_catalog.cache_clear()


def _unpack(volume: explorer.CoarseVolume) -> np.ndarray:
    return np.frombuffer(gzip.decompress(volume.data), dtype="<u2").reshape(volume.shape)


def _expected_indices() -> np.ndarray:
    """The tiny annotation as region indices, canonical (AP, DV, ML)."""
    annotation = tiny_annotation()
    return np.where(annotation == 1, RGT, np.where(annotation == 2, LFT, 0))


class TestRegionTable:
    def test_outside_and_unknown_come_first_then_the_structures_by_label(self, tiny_atlas):
        table = explorer.region_table(tiny_atlas.name)
        assert table.labels.tolist() == [1, 2, 999]
        assert table.acronyms[:2] == ("", "?")
        assert table.acronyms[RGT:] == ("RGT", "LFT", "root")
        assert table.names[RGT] == "Right part"
        assert table.rgb[RGT] == (200, 0, 0)
        assert len(table.acronyms) == len(table.names) == len(table.rgb) == 5

    def test_each_structure_knows_what_it_is_part_of(self, tiny_atlas):
        """By index; nothing (``OUTSIDE``) for the root and for the two that are no structure."""
        table = explorer.region_table(tiny_atlas.name)
        assert table.parents == (explorer.OUTSIDE, explorer.OUTSIDE, RGT + 2, RGT + 2,
                                 explorer.OUTSIDE)

    def test_labels_become_indices(self, tiny_atlas):
        table = explorer.region_table(tiny_atlas.name)
        indices = table.indices(np.array([[0, 1], [2, 999], [7, 123456789]]))
        assert indices.dtype == np.uint16
        assert indices.tolist() == [
            [explorer.OUTSIDE, RGT], [LFT, RGT + 2], [explorer.UNKNOWN, explorer.UNKNOWN]]

    def test_it_is_read_once(self, tiny_atlas):
        assert explorer.region_table(tiny_atlas.name) is explorer.region_table(tiny_atlas.name)


class TestCoarseVolume:
    @pytest.mark.parametrize("shape, stride", [
        ((4, 4, 4), 1),
        ((528, 320, 456), 1),      # allen_mouse_25um: sent whole
        ((1024, 512, 512), 2),     # the rat atlases at 39 µm
        ((1320, 800, 1140), 3),    # allen_mouse_10um
    ])
    def test_the_stride_keeps_it_under_the_budget(self, shape, stride):
        assert explorer.coarse_stride(shape) == stride
        kept = np.prod([-(-n // stride) for n in shape])
        assert kept <= explorer.COARSE_VOXELS

    def test_a_small_atlas_is_sent_whole(self, tiny_atlas):
        volume = explorer.coarse_volume(tiny_atlas.name)
        assert (volume.stride, volume.shape) == (1, (4, 4, 4))
        np.testing.assert_array_equal(_unpack(volume), _expected_indices())

    def test_a_large_one_keeps_one_voxel_per_block(self, tiny_atlas, monkeypatch):
        monkeypatch.setattr(explorer, "COARSE_VOXELS", 8)
        volume = explorer.coarse_volume(tiny_atlas.name)
        assert (volume.stride, volume.shape) == (2, (2, 2, 2))
        # Voxel (a, d, m) is the atlas voxel (a, d, m) * stride + stride // 2.
        np.testing.assert_array_equal(_unpack(volume), _expected_indices()[1::2, 1::2, 1::2])

    def test_the_subsampling_stays_aligned_across_slabs(self, tiny_atlas, monkeypatch):
        """Slabs are read one AP plane at a time here: the grid must not drift."""
        from pixelmap.anatomy import volume as volume_module

        monkeypatch.setattr(volume_module, "_SLAB_BYTES", 1)
        monkeypatch.setattr(explorer, "COARSE_VOXELS", 8)
        volume = explorer.coarse_volume(tiny_atlas.name)
        np.testing.assert_array_equal(_unpack(volume), _expected_indices()[1::2, 1::2, 1::2])

    def test_it_is_built_once_and_shared(self, tiny_atlas, monkeypatch):
        first = explorer.coarse_volume(tiny_atlas.name)
        monkeypatch.setattr(explorer, "canonical_annotation", lambda name: pytest.fail("rebuilt"))
        assert explorer.coarse_volume(tiny_atlas.name) is first

    def test_only_a_few_are_kept(self, tiny_atlas, monkeypatch):
        monkeypatch.setattr(explorer, "_COARSE_KEPT", 1)
        explorer._coarse["another_atlas"] = explorer.CoarseVolume(1, (1, 1, 1), b"")
        explorer.coarse_volume(tiny_atlas.name)
        assert list(explorer._coarse) == [tiny_atlas.name]  # the oldest went


class TestPlaneLabels:
    """Each view is the annotation cut by the plane it is named after."""

    def _plane(self, name, view, fixed_index, **kwargs):
        return explorer.plane_labels(
            name, view=view, fixed_um=fixed_index * RES, x0_um=0.0, y0_um=0.0,
            pitch_um=RES, width=4, height=4, **kwargs)

    def test_sagittal_is_ap_across_and_dv_down(self, tiny_atlas):
        expected = _expected_indices()
        np.testing.assert_array_equal(self._plane(tiny_atlas.name, 0, 0), expected[:, :, 0].T)
        np.testing.assert_array_equal(self._plane(tiny_atlas.name, 0, 3), expected[:, :, 3].T)

    def test_coronal_is_ml_across_and_dv_down(self, tiny_atlas):
        plane = self._plane(tiny_atlas.name, 1, 2)
        np.testing.assert_array_equal(plane, _expected_indices()[2, :, :])
        assert plane[0].tolist() == [0, 0, 0, 0]              # the dorsal slab
        assert plane[1].tolist() == [RGT, RGT, LFT, LFT]      # low ML is the right

    def test_horizontal_is_ml_across_and_ap_down(self, tiny_atlas):
        np.testing.assert_array_equal(
            self._plane(tiny_atlas.name, 2, 1), _expected_indices()[:, 1, :])

    def test_points_outside_the_volume_are_outside_the_brain(self, tiny_atlas):
        plane = explorer.plane_labels(
            tiny_atlas.name, view=1, fixed_um=50.0, x0_um=-50.0, y0_um=-50.0,
            pitch_um=RES, width=8, height=8)
        assert plane.dtype == np.uint16 and plane.shape == (8, 8)
        np.testing.assert_array_equal(plane[2:6, 2:6], _expected_indices()[2, :, :])
        inner = np.zeros((8, 8), dtype=bool)
        inner[2:6, 2:6] = True
        assert not plane[~inner].any()

    def test_a_finer_pitch_repeats_voxels(self, tiny_atlas):
        # ML 3, 15.5, 28, ... µm: voxels 0 1 1 2 2 3 3 (the nearest, at 25 µm).
        plane = explorer.plane_labels(
            tiny_atlas.name, view=1, fixed_um=0.0, x0_um=3.0, y0_um=25.0,
            pitch_um=12.5, width=7, height=1)
        assert plane[0].tolist() == [RGT, RGT, RGT, LFT, LFT, LFT, LFT]

    def test_the_warp_is_read_through(self, tiny_atlas):
        """ML squashed to half about ML 0: the border moves from 37.5 to 18.75 µm."""
        warp = AtlasWarp(bregma_um=(0.0, 0.0, 0.0), ml_squish=0.5)
        plane = explorer.plane_labels(
            tiny_atlas.name, view=1, fixed_um=0.0, x0_um=3.0, y0_um=25.0,
            pitch_um=10.0, width=4, height=1, warp=warp)
        assert plane[0].tolist() == [RGT, RGT, LFT, LFT]   # ML 3, 13 | 23, 33 µm

    @pytest.mark.parametrize("size", [(0, 4), (4, 0), (2000, 2000)])
    def test_an_unreasonable_size_is_refused(self, tiny_atlas, size):
        with pytest.raises(ValueError, match="out of range"):
            explorer.plane_labels(
                tiny_atlas.name, view=0, fixed_um=0.0, x0_um=0.0, y0_um=0.0,
                pitch_um=RES, width=size[0], height=size[1])

    def test_a_pitch_of_zero_is_refused(self, tiny_atlas):
        with pytest.raises(ValueError, match="pitch"):
            explorer.plane_labels(
                tiny_atlas.name, view=0, fixed_um=0.0, x0_um=0.0, y0_um=0.0,
                pitch_um=0.0, width=2, height=2)


class TestFrames:
    def test_the_affine_is_the_warp(self):
        warp = AtlasWarp(bregma_um=(5400.0, 5700.0, 440.0), ap_squish=1.02,
                         ml_squish=0.96, dv_squish=0.94, tilt_deg=4.9)
        matrix, offset = explorer.to_atlas_affine(warp)
        points = np.random.default_rng(0).uniform(-5000, 15000, size=(20, 3))
        np.testing.assert_allclose(points @ matrix.T + offset, warp.to_atlas(points), atol=1e-6)

    def test_no_warp_is_the_identity(self):
        for warp in (None, AtlasWarp(bregma_um=(1.0, 2.0, 3.0))):
            matrix, offset = explorer.to_atlas_affine(warp)
            np.testing.assert_array_equal(matrix, np.eye(3))
            np.testing.assert_array_equal(offset, np.zeros(3))

    def test_bounds_are_the_volume_then_the_warped_volume(self, tiny_atlas):
        lo, hi = explorer.stereotaxic_bounds(tiny_atlas.name, None)
        assert lo.tolist() == [0.0, 0.0, 0.0] and hi.tolist() == [75.0, 75.0, 75.0]
        warp = AtlasWarp(bregma_um=(0.0, 0.0, 0.0), ml_squish=0.5, dv_squish=2.0)
        lo, hi = explorer.stereotaxic_bounds(tiny_atlas.name, warp)
        assert lo.tolist() == [0.0, 0.0, 0.0] and hi.tolist() == [75.0, 37.5, 150.0]

    def test_packed_labels_unpack_to_themselves(self):
        labels = np.arange(12, dtype=np.uint16).reshape(3, 4)
        assert np.frombuffer(explorer.pack_labels(labels, compress=False),
                             dtype="<u2").tolist() == list(range(12))
        assert gzip.decompress(explorer.pack_labels(labels)) == explorer.pack_labels(
            labels, compress=False)


def _request(name, **overrides):
    fields = {
        "atlas_name": name,
        "placement": ProbePlacement(tip_um=(50.0, 25.0, 60.0)),
        "entry_um": (50.0, 25.0, 25.0),
        "bregma_um": (10.0, 20.0, 0.0),
        "bregma_label": "bregma (est.)",
        "display_offset": (10.0, -20.0, 0.0),
        "display_sign": (-1.0, 1.0, 1.0),
        "relative_to": "bregma",
        "electrode_shanks": (0, 0, 1, 1),
        "electrode_xs": (0.0, 32.0, 250.0, 282.0),
        "electrode_ys": (0.0, 0.0, 15.0, 15.0),
        "electrode_selected": (True, False, False, True),
        "tip_length_um": 206.0,
    }
    return atlas_explorer.ExplorerRequest(**{**fields, **overrides})


class TestPose:
    """What is sent again when the probe or the atlas transformation changes."""

    PARTS = ("to_atlas", "bounds", "display", "markers", "probe")

    def test_it_is_the_part_of_a_scene_that_can_change(self, tiny_atlas):
        request = _request(tiny_atlas.name)
        scene = atlas_explorer.build_scene(request)
        pose = atlas_explorer.build_pose(request, scene["shape"], scene["resolution"])
        assert pose["type"] == "pose"
        assert set(pose) == {"type", *self.PARTS}
        for part in self.PARTS:
            assert pose[part] == scene[part]

    def test_it_does_not_read_the_atlas(self, isolated_brainglobe):
        """An atlas that is nowhere on disk: the pose is arithmetic on the snapshot."""
        warp = AtlasWarp(bregma_um=(0.0, 0.0, 0.0), dv_squish=0.5)
        placement = ProbePlacement(tip_um=(50.0, 25.0, 30.0), warp=warp)
        pose = atlas_explorer.build_pose(
            _request("no_such_atlas_25um", placement=placement), [4, 4, 4], [RES, RES, RES])
        assert pose["markers"]["tip"] == [50.0, 25.0, 30.0]
        assert pose["to_atlas"]["matrix"][8] == pytest.approx(2.0)
        assert pose["bounds"]["hi"] == pytest.approx([75.0, 75.0, 37.5])   # squished too

    def test_the_box_is_the_one_read_from_the_atlas(self, tiny_atlas):
        warp = AtlasWarp(bregma_um=(25.0, 25.0, 0.0), ap_squish=0.9, tilt_deg=10.0)
        lo, hi = explorer.frame_bounds((4, 4, 4), (RES, RES, RES), warp)
        expected_lo, expected_hi = explorer.stereotaxic_bounds(tiny_atlas.name, warp)
        np.testing.assert_allclose(lo, expected_lo)
        np.testing.assert_allclose(hi, expected_hi)


class TestScene:
    def test_it_holds_what_the_browser_explores_with(self, tiny_atlas):
        scene = atlas_explorer.build_scene(_request(tiny_atlas.name))
        assert scene["type"] == "scene" and scene["atlas"] == tiny_atlas.name
        assert scene["resolution"] == [RES, RES, RES] and scene["shape"] == [4, 4, 4]
        coarse = scene["coarse"]
        assert (coarse["stride"], coarse["shape"], coarse["gzip"]) == (1, [4, 4, 4], True)
        np.testing.assert_array_equal(
            np.frombuffer(gzip.decompress(coarse["data"]), dtype="<u2").reshape(4, 4, 4),
            _expected_indices())
        assert scene["to_atlas"] == {"matrix": np.eye(3).ravel().tolist(),
                                     "offset": [0.0, 0.0, 0.0]}
        assert scene["bounds"] == {"lo": [0.0, 0.0, 0.0], "hi": [75.0, 75.0, 75.0]}
        assert scene["regions"]["acronyms"][RGT:] == ["RGT", "LFT", "root"]
        assert scene["regions"]["rgb"][3 * RGT:3 * RGT + 3] == [200, 0, 0]
        # Both halves are parts of root, which is part of nothing.
        assert scene["regions"]["parents"] == [0, 0, RGT + 2, RGT + 2, 0]
        assert scene["display"] == {"offset": [10.0, -20.0, 0.0], "sign": [-1.0, 1.0, 1.0],
                                    "relative_to": "bregma"}
        assert scene["markers"] == {"tip": [50.0, 25.0, 60.0], "entry": [50.0, 25.0, 25.0],
                                    "bregma": [10.0, 20.0, 0.0], "bregma_label": "bregma (est.)",
                                    "tip_label": None, "entry_label": None}

    def test_the_legend_quotes_the_tip_and_the_insertion_point(self, tiny_atlas):
        """As the coordinate fields read: not the stereotaxic µm the markers are drawn at."""
        markers = atlas_explorer.build_scene(_request(
            tiny_atlas.name, tip_label=(-40.0, 5.0, 60.0), entry_label=(-40.0, 5.0, 35.0)))["markers"]
        assert markers["tip_label"] == [-40.0, 5.0, 60.0]
        assert markers["entry_label"] == [-40.0, 5.0, 35.0]
        assert markers["tip"] == [50.0, 25.0, 60.0]

    def test_a_browser_that_cannot_gunzip_gets_plain_bytes(self, tiny_atlas):
        coarse = atlas_explorer.build_scene(_request(tiny_atlas.name, gzip=False))["coarse"]
        assert coarse["gzip"] is False
        np.testing.assert_array_equal(
            np.frombuffer(coarse["data"], dtype="<u2").reshape(4, 4, 4), _expected_indices())

    def test_the_probe_is_given_in_its_own_plane(self, tiny_atlas):
        """An untilted probe: x runs along ML, y up the shank (towards dorsal)."""
        probe = atlas_explorer.build_scene(_request(tiny_atlas.name))["probe"]
        assert probe["origin"] == [50.0, 25.0, 60.0]
        assert probe["ex"] == [0.0, 1.0, 0.0] and probe["ey"] == [0.0, 0.0, -1.0]
        assert probe["shank_centres"] == [16.0, 266.0]
        assert (probe["shank_width"], probe["shank_thickness"], probe["electrode_size"]) == (
            70.0, 24.0, 12.0)
        assert probe["tip_length"] == 206.0 and probe["y_top"] == 10_000.0 - 206.0
        assert probe["y_max"] == 15.0
        assert probe["selected"] == [1, 0, 0, 1]

    def test_a_tilted_probe_keeps_unit_axes(self, tiny_atlas):
        placement = ProbePlacement(tip_um=(0.0, 0.0, 0.0), pitch_deg=20.0, yaw_deg=-10.0,
                                   shank_orientation_deg=35.0)
        probe = atlas_explorer.build_scene(_request(tiny_atlas.name, placement=placement))["probe"]
        ex, ey = np.array(probe["ex"]), np.array(probe["ey"])
        assert np.linalg.norm(ex) == pytest.approx(1.0) and np.linalg.norm(ey) == pytest.approx(1.0)
        assert float(ex @ ey) == pytest.approx(0.0, abs=1e-12)
        np.testing.assert_allclose(
            placement.to_stereotaxic(np.array([[30.0, 400.0]]))[0], 30.0 * ex + 400.0 * ey)

    def test_the_warp_reaches_the_scene(self, tiny_atlas):
        warp = AtlasWarp(bregma_um=(0.0, 0.0, 0.0), ml_squish=0.5)
        request = _request(tiny_atlas.name,
                           placement=ProbePlacement(tip_um=(0.0, 0.0, 0.0), warp=warp))
        scene = atlas_explorer.build_scene(request)
        assert scene["to_atlas"]["matrix"] == [1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0]
        assert scene["bounds"]["hi"] == [75.0, 37.5, 75.0]
        assert request.warp is warp
        # A warp that does nothing is no warp.
        neutral = ProbePlacement(tip_um=(0.0, 0.0, 0.0), warp=AtlasWarp(bregma_um=(1.0, 1.0, 1.0)))
        assert _request(tiny_atlas.name, placement=neutral).warp is None


class TestDetail:
    def _view(self, **overrides):
        return {"view": 1, "fixed": 50.0, "x0": 0.0, "y0": 0.0, "pitch": RES,
                "width": 4, "height": 4, **overrides}

    def test_each_view_asked_for_is_answered(self, tiny_atlas):
        reply = atlas_explorer.build_detail(
            tiny_atlas.name, None, {"token": 7, "views": [self._view(), self._view(view=2)]})
        assert reply["type"] == "detail" and reply["token"] == 7
        assert [part["view"] for part in reply["views"]] == [1, 2]
        first = reply["views"][0]
        assert {k: first[k] for k in ("fixed", "x0", "y0", "pitch", "width", "height", "gzip")} == {
            "fixed": 50.0, "x0": 0.0, "y0": 0.0, "pitch": RES, "width": 4, "height": 4,
            "gzip": True}
        np.testing.assert_array_equal(
            np.frombuffer(gzip.decompress(first["data"]), dtype="<u2").reshape(4, 4),
            _expected_indices()[2, :, :])

    def test_uncompressed_on_request(self, tiny_atlas):
        reply = atlas_explorer.build_detail(
            tiny_atlas.name, None, {"views": [self._view()]}, compress=False)
        assert reply["token"] is None and reply["views"][0]["gzip"] is False
        assert len(reply["views"][0]["data"]) == 4 * 4 * 2

    @pytest.mark.parametrize("bad", [
        {"view": 3}, {"view": -1}, {"view": "sagittal"}, {"pitch": 0.0}, {"pitch": -1.0},
        {"fixed": float("nan")}, {"x0": float("inf")}, {"width": 0}, {"width": 5000, "height": 5000},
        {"height": None},
    ])
    def test_a_malformed_view_is_left_out_not_raised(self, tiny_atlas, bad):
        reply = atlas_explorer.build_detail(
            tiny_atlas.name, None, {"token": 1, "views": [self._view(**bad), self._view()]})
        assert len(reply["views"]) == 1 and reply["views"][0]["view"] == 1

    def test_a_missing_field_is_left_out(self, tiny_atlas):
        view = self._view()
        del view["pitch"]
        assert atlas_explorer.build_detail(tiny_atlas.name, None, {"views": [view, 3]})["views"] == []

    @pytest.mark.parametrize("message", [{}, {"views": None}, {"views": "all"}, {"views": {}}])
    def test_a_message_without_views_gets_an_empty_reply(self, tiny_atlas, message):
        assert atlas_explorer.build_detail(tiny_atlas.name, None, message)["views"] == []

    def test_no_more_than_the_three_views_on_screen(self, tiny_atlas):
        reply = atlas_explorer.build_detail(
            tiny_atlas.name, None, {"views": [self._view() for _ in range(10)]})
        assert len(reply["views"]) == 3

    def test_it_matches_what_region_lookup_says(self, tiny_atlas):
        """The explorer and the overlay read the same voxel for the same point."""
        table = explorer.region_table(tiny_atlas.name)
        reply = atlas_explorer.build_detail(
            tiny_atlas.name, None, {"views": [self._view(view=2, fixed=30.0)]}, compress=False)
        plane = np.frombuffer(reply["views"][0]["data"], dtype="<u2").reshape(4, 4)
        for row in range(4):          # AP
            for col in range(4):      # ML
                found = atlas_module.lookup_regions(
                    tiny_atlas.name, np.array([[row * RES, col * RES, 30.0]]))[0]
                assert table.acronyms[plane[row, col]] == (found.acronym if found else "")


class TestRegionMatches:
    """The reply to ``region_search``: what *Highlight regions* lists and outlines."""

    def _search(self, tiny_atlas, query, token=7):
        return atlas_explorer.build_region_matches(
            tiny_atlas.name, {"type": "region_search", "token": token, "query": query})

    def test_a_region_comes_with_the_index_it_is_painted_with(self, tiny_atlas):
        reply = self._search(tiny_atlas, "RGT")
        assert reply["type"] == "regions" and reply["token"] == 7
        assert reply["matches"][0] == {
            "id": 1, "index": RGT, "acronym": "RGT", "name": "Right part", "indices": [RGT]}

    def test_a_parent_comes_with_its_descendants(self, tiny_atlas):
        """``root`` owns no voxel: its outline is that of the regions below it."""
        root = self._search(tiny_atlas, "root")["matches"][0]
        assert (root["id"], root["index"]) == (999, RGT + 2)
        assert root["indices"] == [RGT, LFT, RGT + 2]

    def test_it_finds_what_the_tip_search_finds(self, tiny_atlas):
        """Same engine, same list of structures, same order."""
        catalog = search_module.region_catalog(tiny_atlas.name)
        for query in ("part", "lft", "rigth part", "ro"):
            expected = [entry.atlas_id for entry in search_module.search_regions(query, catalog)]
            assert expected, query
            assert [m["id"] for m in self._search(tiny_atlas, query)["matches"]] == expected

    def test_indices_are_those_of_the_scene(self, tiny_atlas):
        acronyms = atlas_explorer.build_scene(_request(tiny_atlas.name))["regions"]["acronyms"]
        for match in self._search(tiny_atlas, "part")["matches"]:
            assert acronyms[match["index"]] == match["acronym"]

    @pytest.mark.parametrize("query", ["", "   ", None, 12, ["RGT"], "no such region zzz"])
    def test_nothing_to_look_for_finds_nothing(self, tiny_atlas, query):
        assert self._search(tiny_atlas, query, token=3) == {
            "type": "regions", "token": 3, "matches": []}

    def test_a_scene_carries_the_regions_the_session_highlights(self, tiny_atlas):
        """In the order they were picked, as a search would describe them."""
        scene = atlas_explorer.build_scene(_request(tiny_atlas.name, highlighted=(999, 2)))
        assert [m["acronym"] for m in scene["highlights"]] == ["root", "LFT"]
        assert scene["highlights"][0] == self._search(tiny_atlas, "root")["matches"][0]
        assert atlas_explorer.build_scene(_request(tiny_atlas.name))["highlights"] == []

    def test_an_id_the_atlas_does_not_have_is_left_out(self, tiny_atlas):
        entries = atlas_explorer.region_entries(tiny_atlas.name, (1, 123456, 2))
        assert [m["id"] for m in entries] == [1, 2]

    def test_a_message_without_a_query_gets_an_empty_reply(self, tiny_atlas):
        assert atlas_explorer.build_region_matches(tiny_atlas.name, {}) == {
            "type": "regions", "token": None, "matches": []}
