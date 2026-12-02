"""The atlases that ship with PixelMap: the registry, and how the loader opens them.

Two kinds of test.  Those on the real atlases check what a user gets: both are
in the package, listed, and open with an empty BrainGlobe directory and no
network.  Those that damage files use the ``tiny_atlas`` fixture
(``conftest.py``) instead: a 4 × 4 × 4 atlas in a temporary folder that takes
the place of the package folder.  ``isolated_brainglobe`` points
brainglobe-atlasapi at an empty temporary directory, so ``~/.brainglobe`` is
never touched.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from pixelmap.anatomy import atlas as atlas_module
from pixelmap.anatomy import extra_atlases
from pixelmap.anatomy._registry_snapshot import REGISTRY_SNAPSHOT

REAL_NAMES = ("rat_waxholm_enhanced_Beau2026", "rat_waxholm_enhanced_warped_Beau2026")
REAL_SHAPES = {
    "rat_waxholm_enhanced_Beau2026": (1024, 512, 512),
    "rat_waxholm_enhanced_warped_Beau2026": (1022, 418, 462),
}
PACKAGE_DIR = Path(extra_atlases.__file__).resolve().parent


def _must_not_be_called(*args, **kwargs):
    raise AssertionError("BrainGlobe must never be asked for an atlas that ships with PixelMap")


def _files(folder):
    """Every file under ``folder`` with its size and modification time."""
    return {
        p.relative_to(folder).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in folder.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }


@pytest.fixture
def no_bucket(monkeypatch):
    """Any attempt to reach BrainGlobe's bucket fails the test."""
    from brainglobe_atlasapi import bg_atlas

    monkeypatch.setattr(bg_atlas.BrainGlobeAtlas, "download", _must_not_be_called)
    monkeypatch.setattr(bg_atlas, "check_s3_status", _must_not_be_called)
    monkeypatch.setattr(bg_atlas, "check_internet_connection", _must_not_be_called)


class TestRegistry:
    """What ships: two rat atlases."""

    def test_the_two_rat_atlases_are_registered(self):
        assert tuple(extra_atlases.EXTRA_ATLASES) == REAL_NAMES
        for name, entry in extra_atlases.EXTRA_ATLASES.items():
            assert entry.name == name
            assert entry.version == "1.0" and entry.version_dir == "1_0"
            assert entry.description and entry.citation

    def test_is_extra_tells_them_from_brainglobe_atlases(self):
        assert all(extra_atlases.is_extra(name) for name in REAL_NAMES)
        assert not extra_atlases.is_extra("whs_sd_rat_39um")
        assert not extra_atlases.is_extra("allen_mouse_25um")

    def test_their_files_are_in_the_package(self):
        """Nothing to install: the atlas tree is next to the module."""
        assert extra_atlases.ATLAS_DIR == PACKAGE_DIR
        assert extra_atlases.available() == list(REAL_NAMES)
        for name in REAL_NAMES:
            assert extra_atlases.is_present(name)
            manifest_path = extra_atlases.manifest_path(name)
            assert manifest_path == (
                PACKAGE_DIR / "brainglobe-atlasapi" / "atlases" / name / "1_0" / "manifest.json")
            manifest = json.loads(manifest_path.read_text())
            entry = extra_atlases.EXTRA_ATLASES[name]
            assert manifest["name"] == name
            assert manifest["version"] == entry.version
            assert manifest["description"] == entry.description
            assert manifest["citation"] == entry.citation

    def test_the_package_data_covers_the_atlas_tree(self):
        """A wheel holds the atlases: the tree is declared as package data."""
        import tomllib

        pyproject = tomllib.loads(
            (PACKAGE_DIR.parents[2] / "pyproject.toml").read_text(encoding="utf-8"))
        patterns = pyproject["tool"]["setuptools"]["package-data"]["pixelmap"]
        assert "anatomy/extra_atlases/brainglobe-atlasapi/**/*" in patterns

    def test_an_atlas_without_files_is_not_present(self, tiny_atlas):
        assert extra_atlases.is_present(tiny_atlas.name) is True
        shutil.rmtree(tiny_atlas.tree)
        assert extra_atlases.is_present(tiny_atlas.name) is False
        assert extra_atlases.available() == []
        message = extra_atlases.missing_message(tiny_atlas.name)
        assert tiny_atlas.name in message and "Reinstall PixelMap" in message
        assert not extra_atlases.is_present("allen_mouse_25um")


class TestTheRealAtlases:
    """What a fresh install gets: both atlases, with nothing downloaded."""

    @pytest.fixture(autouse=True)
    def _fresh_machine(self, isolated_brainglobe, no_bucket):
        self.brainglobe_dir = isolated_brainglobe

    def test_they_are_listed_and_local_from_the_start(self):
        names = atlas_module.list_atlases()
        for name in REAL_NAMES:
            assert name in names
            assert atlas_module.is_downloaded(name) is True

    @pytest.mark.parametrize("name", REAL_NAMES)
    def test_they_open_without_brainglobe_or_the_network(self, name):
        before = _files(PACKAGE_DIR / "brainglobe-atlasapi")

        atlas_module.ensure_downloaded(name)

        assert tuple(atlas_module.get_atlas(name).shape) == REAL_SHAPES[name]
        assert atlas_module.orientation_code(name) == "asr"
        centre = atlas_module.volume_center_um(name)
        assert atlas_module.lookup_regions(name, np.array([centre]))[0] is not None
        # Opened in place: nothing written to the package (it may be read-only)
        # and nothing copied into BrainGlobe's directory.
        assert _files(PACKAGE_DIR / "brainglobe-atlasapi") == before
        assert not list(self.brainglobe_dir.rglob("*"))

    def test_both_hold_the_same_structures(self):
        first, second = (atlas_module.get_atlas(name).structures for name in REAL_NAMES)
        assert sorted(first) == sorted(second)
        assert all(first[i]["acronym"] == second[i]["acronym"] for i in first)

    def test_the_warped_entry_is_the_bregma_of_its_manifest(self):
        name = REAL_NAMES[1]
        manifest = atlas_module.get_atlas(name).metadata
        assert atlas_module.reference_params(name)["bregma_um"] == tuple(
            manifest["bregma"]["um_ap_ml_dv"])


class TestListAtlases:
    """The selector offers the atlases that ship with PixelMap among the others."""

    REGISTRY = ("allen_mouse_25um", "swc_female_rat_50um", "whs_sd_rat_39um",
                "whs_sd_swc_female_rat_39um", "zzz_last_atlas")

    @pytest.fixture(autouse=True)
    def _registry(self, monkeypatch):
        monkeypatch.setattr(atlas_module, "_registry_from_disk", lambda: list(self.REGISTRY))
        atlas_module.list_atlases.cache_clear()
        yield
        atlas_module.list_atlases.cache_clear()

    def test_offered_with_an_empty_brainglobe_directory(self, tiny_atlas):
        assert tiny_atlas.name in atlas_module.list_atlases()

    def test_not_offered_when_its_files_are_missing(self, tiny_atlas):
        shutil.rmtree(tiny_atlas.tree)
        assert atlas_module.list_atlases() == list(self.REGISTRY)

    def test_they_sit_together_after_the_waxholm_rats(self):
        assert atlas_module.list_atlases() == [
            "allen_mouse_25um", "swc_female_rat_50um", "whs_sd_rat_39um",
            "whs_sd_swc_female_rat_39um", *REAL_NAMES, "zzz_last_atlas"]

    def test_they_go_last_when_the_registry_has_no_waxholm_rat(self, monkeypatch):
        monkeypatch.setattr(atlas_module, "_registry_from_disk", lambda: ["a_atlas", "b_atlas"])
        atlas_module.list_atlases.cache_clear()
        assert atlas_module.list_atlases() == ["a_atlas", "b_atlas", *REAL_NAMES]

    def test_an_atlas_the_registry_already_lists_is_not_repeated(self, monkeypatch):
        monkeypatch.setattr(extra_atlases, "available", lambda: ["whs_sd_rat_39um"])
        assert atlas_module.list_atlases() == list(self.REGISTRY)

    def test_the_real_atlases_follow_the_real_waxholm_rats(self, isolated_brainglobe,
                                                           monkeypatch):
        """On the bundled registry snapshot, as on a machine that is offline."""
        monkeypatch.setattr(atlas_module, "_registry_from_disk", lambda: None)
        monkeypatch.setattr(atlas_module, "_refresh_registry_in_background", lambda: None)
        atlas_module.list_atlases.cache_clear()

        names = atlas_module.list_atlases()

        at = names.index("whs_sd_swc_female_rat_39um")
        assert tuple(names[at + 1:at + 3]) == REAL_NAMES
        assert len(names) == len(REGISTRY_SNAPSHOT) + 2

    def test_the_registry_part_stays_memoised(self, tiny_atlas, monkeypatch):
        calls = []

        def _once():
            calls.append(True)
            return list(self.REGISTRY)

        monkeypatch.setattr(atlas_module, "_registry_from_disk", _once)
        atlas_module.list_atlases.cache_clear()
        for _ in range(5):
            atlas_module.list_atlases()
        assert len(calls) == 1


class TestLoader:
    """``get_atlas`` and friends, on an atlas BrainGlobe has never heard of."""

    def test_it_is_local_from_the_start(self, tiny_atlas, no_bucket):
        assert atlas_module.is_downloaded(tiny_atlas.name) is True

        atlas_module.ensure_downloaded(tiny_atlas.name)

        assert atlas_module.orientation_code(tiny_atlas.name) == "asr"
        assert atlas_module.volume_center_um(tiny_atlas.name) == (50.0, 50.0, 50.0)
        assert not list(tiny_atlas.brainglobe_dir.rglob("*"))

    def test_it_answers_region_lookups(self, tiny_atlas, no_bucket):
        # (AP, ML, DV) µm at 25 µm per voxel: a low ML index is the animal's right.
        found = atlas_module.lookup_regions(tiny_atlas.name, np.array([
            [0.0, 10.0, 50.0],   # ML voxel 0
            [0.0, 60.0, 50.0],   # ML voxel 2
            [0.0, 10.0, 0.0],    # dorsal-most slab: outside the brain
        ]))

        assert [r.acronym if r else None for r in found] == ["RGT", "LFT", None]
        assert found[0].name == "Right part" and found[0].rgb == (200, 0, 0)

    def test_brainglobe_is_pointed_at_the_package_folder_for_it_only(self, tiny_atlas,
                                                                     monkeypatch):
        built = []

        class _Atlas:
            def __init__(self, name, **kwargs):
                built.append((name, kwargs))

        monkeypatch.setattr(atlas_module, "BrainGlobeAtlas", _Atlas)

        atlas_module.get_atlas(tiny_atlas.name)
        atlas_module.get_atlas("allen_mouse_25um")

        assert built == [
            (tiny_atlas.name, {"brainglobe_dir": tiny_atlas.folder, "check_latest": False}),
            ("allen_mouse_25um", {"check_latest": False}),
        ]

    def test_without_its_files_brainglobe_is_never_asked(self, tiny_atlas, monkeypatch):
        """It would ask its bucket, and answer "not a valid atlas name"."""
        shutil.rmtree(tiny_atlas.tree)
        monkeypatch.setattr(atlas_module, "BrainGlobeAtlas", _must_not_be_called)

        assert atlas_module.is_downloaded(tiny_atlas.name) is False
        with pytest.raises(extra_atlases.ExtraAtlasError, match="ships with PixelMap"):
            atlas_module.get_atlas(tiny_atlas.name)
        with pytest.raises(extra_atlases.ExtraAtlasError, match="Reinstall PixelMap"):
            atlas_module.ensure_downloaded(tiny_atlas.name)

    def test_is_downloaded_does_not_look_in_brainglobes_directory(self, tiny_atlas,
                                                                  monkeypatch):
        monkeypatch.setattr(atlas_module, "get_downloaded_atlases", _must_not_be_called)
        assert atlas_module.is_downloaded(tiny_atlas.name) is True

    def test_missing_chunks_are_an_error_not_a_download(self, tiny_atlas, no_bucket):
        """A damaged install must not send brainglobe to its bucket for the chunks."""
        chunks = (tiny_atlas.tree / "annotation-sets" / f"{tiny_atlas.name}-annotation"
                  / "1_0" / "annotations_compressed.ome.zarr" / "s0" / "c")
        shutil.rmtree(chunks)
        fetched = []
        atlas = atlas_module.get_atlas(tiny_atlas.name)
        atlas.fs = type("NoS3", (), {"get": lambda self, *a, **k: fetched.append(a)})()

        assert atlas_module.is_downloaded(tiny_atlas.name) is False
        with pytest.raises(extra_atlases.ExtraAtlasError, match="missing its annotation data"):
            atlas_module.ensure_downloaded(tiny_atlas.name)
        assert fetched == []
