"""
Pytest fixtures shared across all tests.

Provides common test data including wiring DataFrames for all probe types
and sample electrode selections for testing.
"""

from pathlib import Path

import pandas as pd
import pytest

from pixelmap.constants import WIRING_FILE_MAP


@pytest.fixture
def wiring_maps_dir():
    """Path to wiring maps directory."""
    return Path(__file__).parent.parent / "pixelmap" / "wiring_maps"


@pytest.fixture
def wiring_df_1_0(wiring_maps_dir):
    """Load wiring DataFrame for Neuropixels 1.0 probe."""
    wiring_file = wiring_maps_dir / WIRING_FILE_MAP["1.0"][1]
    return pd.read_csv(wiring_file)


@pytest.fixture
def wiring_df_2_0_1shank(wiring_maps_dir):
    """Load wiring DataFrame for Neuropixels 2.0 single-shank probe."""
    wiring_file = wiring_maps_dir / WIRING_FILE_MAP["2.0-1shank"][1]
    return pd.read_csv(wiring_file)


@pytest.fixture
def wiring_df_2_0_4shanks(wiring_maps_dir):
    """Load wiring DataFrame for Neuropixels 2.0 four-shank probe."""
    wiring_file = wiring_maps_dir / WIRING_FILE_MAP["2.0-4shanks"][1]
    return pd.read_csv(wiring_file)


@pytest.fixture
def sample_electrodes_1shank():
    """Sample valid electrode selection for single-shank probe."""
    # Simple selection: first 10 electrodes on shank 0
    return [[0, i] for i in range(0, 20, 2)]


@pytest.fixture
def sample_electrodes_4shanks():
    """Sample valid electrode selection for four-shank probe."""
    # 5 electrodes from each shank
    electrodes = []
    for shank in range(4):
        for electrode in range(0, 10, 2):
            electrodes.append([shank, electrode])
    return electrodes


@pytest.fixture
def tmp_imro_file(tmp_path):
    """Provide temporary file path for IMRO file testing."""
    return tmp_path / "test_channelmap.imro"


# --------------------------------------------------------------------------
# BrainGlobe directory and a tiny atlas for the tests of the atlases that ship
# with PixelMap (pixelmap.anatomy.extra_atlases)
# --------------------------------------------------------------------------

def _reset_atlas_caches():
    from pixelmap.anatomy import atlas as atlas_module

    atlas_module.release_atlas_memory()
    atlas_module.get_atlas.cache_clear()
    atlas_module.canonical_annotation.cache_clear()
    atlas_module.derive_origin_from_ac.cache_clear()
    atlas_module._region_info_from_id.cache_clear()
    atlas_module.list_atlases.cache_clear()


def isolate_brainglobe(monkeypatch, base):
    """Point brainglobe-atlasapi at an empty directory under ``base``; return it.

    ``BRAINGLOBE_CONFIG_DIR`` is how brainglobe is told where its
    configuration is, but it reads the variable once, when it is imported —
    long before a test runs — so the paths it derived from it are replaced as
    well.  Undone by ``monkeypatch``; call :func:`_reset_atlas_caches` after.
    """
    import brainglobe_atlasapi.config as bg_config

    config_dir = base / "brainglobe-config"
    brainglobe_dir = base / "brainglobe"
    config_dir.mkdir()
    brainglobe_dir.mkdir()
    (config_dir / bg_config.CONFIG_FILENAME).write_text(
        "[default_dirs]\n"
        f"brainglobe_dir = {brainglobe_dir}\n"
        f"interm_download_dir = {brainglobe_dir}\n"
    )
    monkeypatch.setenv("BRAINGLOBE_CONFIG_DIR", str(config_dir))
    monkeypatch.setattr(bg_config, "CONFIG_DIR", config_dir)
    monkeypatch.setattr(bg_config, "CONFIG_PATH", config_dir / bg_config.CONFIG_FILENAME)
    assert bg_config.get_brainglobe_dir() == brainglobe_dir
    _reset_atlas_caches()
    return brainglobe_dir


@pytest.fixture
def isolated_brainglobe(tmp_path, monkeypatch):
    """An empty BrainGlobe directory, away from ``~/.brainglobe``; returns it."""
    yield isolate_brainglobe(monkeypatch, tmp_path)
    _reset_atlas_caches()


#: The 4 × 4 × 4 annotation of the tiny atlas, indexed (AP, DV, ML) at 25 µm:
#: the low-ML half is region 1 (RGT), the high-ML half region 2 (LFT), and the
#: dorsal-most slab is outside the brain.
TINY_ATLAS_RESOLUTION_UM = 25.0


def tiny_annotation():
    import numpy as np

    annotation = np.zeros((4, 4, 4), dtype=np.uint32)
    annotation[:, 1:, :2] = 1
    annotation[:, 1:, 2:] = 2
    return annotation


def _ome_group_json(scale_mm: float) -> dict:
    """The ``zarr.json`` of an OME-Zarr group as brainglobe v3 writes it."""
    axes = [
        {"name": name, "type": "space", "unit": "millimeter",
         "orientation": {"type": "anatomical", "value": value}}
        for name, value in (("z", "anterior-to-posterior"),
                            ("y", "superior-to-inferior"),
                            ("x", "right-to-left"))
    ]
    return {
        "attributes": {"ome": {"version": "0.5", "multiscales": [{
            "datasets": [{"path": "s0", "coordinateTransformations": [
                {"type": "scale", "scale": [scale_mm] * 3},
                {"type": "translation", "translation": [0.0, 0.0, 0.0]},
            ]}],
            "name": "/",
            "axes": axes,
        }]}},
        "zarr_format": 3,
        "node_type": "group",
    }


def _write_ome_store(path, shape, dtype, data=None):
    """An OME-Zarr store with one level, ``s0``; without ``data``, no chunks."""
    import json

    import zarr

    path.mkdir(parents=True)
    (path / "zarr.json").write_text(
        json.dumps(_ome_group_json(TINY_ATLAS_RESOLUTION_UM / 1000.0)))
    array = zarr.create_array(
        store=str(path / "s0"), shape=shape, dtype=dtype, chunks=shape,
        compressors=zarr.codecs.ZstdCodec(level=0), fill_value=0,
        dimension_names=("z", "y", "x"),
    )
    if data is not None:
        array[:] = data


def build_tiny_atlas_tree(root, name: str, version: str = "1.0"):
    """Write a complete BrainGlobe-v3 atlas under ``root/brainglobe-atlasapi``.

    Same folders and same ``zarr.json`` / manifest structure as the atlases
    that ship with PixelMap, at the size of a test: the
    annotation of :func:`tiny_annotation`, hemispheres, a three-row
    terminology, and a template store that holds its description only.
    """
    import json

    import numpy as np

    tree = root / "brainglobe-atlasapi"
    vdir = version.replace(".", "_")
    annotation = tiny_annotation()
    shape = annotation.shape

    def component(kind, component_name):
        return {"name": component_name, "version": version,
                "location": f"/{kind}/{component_name}/{vdir}"}

    template = component("templates", f"{name}-template")
    terminology = component("terminologies", f"{name}-terminology")
    space = {**component("coordinate-spaces", f"{name}-space"), "template": template}
    annotation_set = {**component("annotation-sets", f"{name}-annotation"),
                      "template": template, "terminology": terminology}

    atlas_dir = tree / "atlases" / name / vdir
    atlas_dir.mkdir(parents=True)
    (atlas_dir / "manifest.json").write_text(json.dumps({
        "name": name,
        "location": f"/atlases/{name}/{vdir}",
        "citation": "none: a test atlas",
        "atlas_link": "",
        "species": "Test animal",
        "symmetric": True,
        "resolution": [TINY_ATLAS_RESOLUTION_UM] * 3,
        "orientation": "asr",
        "version": version,
        "shape": list(shape),
        "additional_references": [],
        "atlas_packager": "the test suite",
        "coordinate_space": space,
        "terminology": terminology,
        "annotation_set": annotation_set,
        "template": template,
    }, indent=4))

    space_dir = tree / space["location"][1:]
    space_dir.mkdir(parents=True)
    (space_dir / "manifest.json").write_text(json.dumps(space, indent=4))

    terminology_dir = tree / terminology["location"][1:]
    terminology_dir.mkdir(parents=True)
    (terminology_dir / "terminology.csv").write_text(
        "identifier,parent_identifier,annotation_value,name,abbreviation,"
        "color_hex_triplet,root_identifier_path\n"
        "999,,999,root,root,#FFFFFF,[999]\n"
        '1,999,1,Right part,RGT,#C80000,"[999, 1]"\n'
        '2,999,2,Left part,LFT,#00C800,"[999, 2]"\n'
    )

    annotation_dir = tree / annotation_set["location"][1:]
    _write_ome_store(annotation_dir / "annotations_compressed.ome.zarr",
                     shape, "uint32", annotation)
    hemispheres = np.ones(shape, dtype=np.uint8)
    hemispheres[:, :, :2] = 2
    _write_ome_store(annotation_dir / "hemispheres.ome.zarr", shape, "uint8", hemispheres)
    _write_ome_store(tree / template["location"][1:] / "template.ome.zarr", shape, "uint16")
    return tree


TINY_ATLAS_NAME = "tiny_test_rat_atlas"


@pytest.fixture
def tiny_atlas(isolated_brainglobe, tmp_path, monkeypatch):
    """A tiny atlas standing in for the ones that ship with PixelMap.

    Its tree is written to a temporary folder that takes the place of the
    package folder (``extra_atlases.ATLAS_DIR``), and the registry is replaced
    by one holding only this atlas: a test can then damage the files without
    touching the real ones.  BrainGlobe's own directory is empty.  Returns a
    namespace: ``name``, ``folder`` (the stand-in for the package folder),
    ``tree`` (``folder/brainglobe-atlasapi``), ``entry`` (its registry entry)
    and ``brainglobe_dir``.
    """
    from types import SimpleNamespace

    from pixelmap.anatomy import extra_atlases

    folder = tmp_path / "package"
    tree = build_tiny_atlas_tree(folder, TINY_ATLAS_NAME)
    entry = extra_atlases.ExtraAtlas(name=TINY_ATLAS_NAME, version="1.0")
    monkeypatch.setattr(extra_atlases, "ATLAS_DIR", folder)
    monkeypatch.setattr(extra_atlases, "EXTRA_ATLASES", {TINY_ATLAS_NAME: entry})
    _reset_atlas_caches()
    return SimpleNamespace(name=TINY_ATLAS_NAME, folder=folder, tree=tree,
                           entry=entry, brainglobe_dir=isolated_brainglobe)
