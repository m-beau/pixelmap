"""PixelMap's two rat atlases and the three rat reference entries, on the real data.

Skipped unless the material to compare against is there: ``atlas_handoff/`` at
the repository root, holding ``atlases.json`` and ``calibration_points.csv``.
That folder is local material and is not part of the repository; everything
this module compares against is read from it at run time.

The two atlases themselves ship with PixelMap and are opened from the package,
with BrainGlobe pointed at an empty temporary directory rather than
``~/.brainglobe``.  The Waxholm atlas itself (``whs_sd_rat_39um``) is only
tested when it is already downloaded: nothing here downloads anything.
"""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from pixelmap.anatomy import atlas as atlas_module
from pixelmap.anatomy import extra_atlases
from pixelmap.anatomy.transform import AtlasWarp, bregma_to_atlas_um
from tests.conftest import _reset_atlas_caches, isolate_brainglobe

ROOT = Path(__file__).resolve().parent.parent
HANDOFF = ROOT / "atlas_handoff"
CHECK_SCRIPT = ROOT / "scripts" / "check_atlas_reference.py"

ENHANCED = "rat_waxholm_enhanced_Beau2026"
WARPED = "rat_waxholm_enhanced_warped_Beau2026"
WAXHOLM = "whs_sd_rat_39um"
NEW_ATLASES = (ENHANCED, WARPED)

_REQUIRED = [HANDOFF / "atlases.json", HANDOFF / "calibration_points.csv"]
pytestmark = pytest.mark.skipif(
    not all(path.is_file() for path in _REQUIRED),
    reason="needs atlas_handoff/ (atlases.json, calibration_points.csv)",
)

#: A recorded error is rounded to three decimals (mm).
RECORDED_MM = 0.001


@pytest.fixture(scope="module")
def handoff() -> dict:
    return json.loads((HANDOFF / "atlases.json").read_text())


@pytest.fixture(scope="module")
def check():
    """The functions of scripts/check_atlas_reference.py."""
    return runpy.run_path(str(CHECK_SCRIPT))


@pytest.fixture(scope="module")
def points(check):
    return check["load_points"](HANDOFF / "calibration_points.csv")


def _acronym(name: str, atlas_um) -> str | None:
    region = atlas_module.lookup_regions(name, np.array([atlas_um], dtype=float))[0]
    return None if region is None else region.acronym


def _typed_to_atlas_um(name: str, typed_um) -> tuple[float, float, float]:
    """Typed bregma-relative coordinates → the atlas µm the GUI reads there.

    The GUI's own path: ``_from_display`` (a translation by the entry's
    bregma), then ``_atlas_warp().to_atlas`` unless the warp is the identity.
    """
    entry = atlas_module.reference_params(name)
    stereotaxic = bregma_to_atlas_um(
        tuple(typed_um), bregma_um=entry["bregma_um"], dv_squish=1.0, tilt_deg=0.0)
    warp = AtlasWarp(
        bregma_um=entry["bregma_um"], ap_squish=entry["ap_squish"],
        ml_squish=entry["ml_squish"], dv_squish=entry["dv_squish"],
        tilt_deg=entry["tilt_deg"])
    return stereotaxic if warp.is_identity else tuple(warp.to_atlas(stereotaxic))


def _entry_numbers(entry: dict) -> dict:
    return {
        "bregma_um": tuple(float(c) for c in entry["bregma_um"]),
        **{key: float(entry[key]) for key in ("ap_squish", "ml_squish", "dv_squish", "tilt_deg")},
        "defined": bool(entry.get("defined")),
        "source": entry["source"],
    }


class TestTheCodeAgreesWithTheHandoff:
    """One source: the numbers and texts in the code are those of atlases.json."""

    @pytest.mark.parametrize("name", NEW_ATLASES)
    def test_registry_entry(self, handoff, name):
        recorded, entry = handoff["atlases"][name], extra_atlases.EXTRA_ATLASES[name]
        assert entry.version == recorded["version"]
        assert entry.description == recorded["description"]
        assert entry.citation == recorded["citation"]

    @pytest.mark.parametrize("name", NEW_ATLASES)
    def test_reference_entry_of_a_new_atlas(self, handoff, name):
        assert _entry_numbers(atlas_module.reference_params(name)) == _entry_numbers(
            handoff["atlases"][name]["reference"])

    def test_reference_entry_of_the_waxholm_rats(self, handoff):
        existing = handoff["existing_atlas"]
        assert existing["measured_on"] == WAXHOLM
        assert WAXHOLM.startswith(existing["prefix"])
        assert _entry_numbers(atlas_module.reference_params(WAXHOLM)) == _entry_numbers(
            existing["reference"])
        # ... which is not the entry that was there before.
        assert atlas_module.reference_params(WAXHOLM)["bregma_um"] != tuple(
            existing["entry_in_pixelmap_now"]["bregma_um"])


class TestTheNewAtlases:
    @pytest.fixture(scope="class", autouse=True)
    def brainglobe_dir(self, tmp_path_factory):
        """BrainGlobe's own directory, empty: the atlases come from the package."""
        with pytest.MonkeyPatch.context() as monkeypatch:
            yield isolate_brainglobe(monkeypatch, tmp_path_factory.mktemp("bg"))
            _reset_atlas_caches()
        _reset_atlas_caches()

    def test_they_are_listed_and_local(self, brainglobe_dir):
        names = atlas_module.list_atlases()
        for name in NEW_ATLASES:
            assert extra_atlases.is_present(name)
            assert atlas_module.is_downloaded(name)
            assert name in names
        assert names.index(WARPED) == names.index(ENHANCED) + 1
        assert not list(brainglobe_dir.rglob("*"))

    @pytest.mark.parametrize("name", NEW_ATLASES)
    def test_shape_resolution_and_orientation(self, handoff, name):
        recorded = handoff["atlases"][name]
        atlas = atlas_module.get_atlas(name)
        assert list(atlas.shape) == recorded["shape"]
        assert list(atlas.resolution) == recorded["resolution_um"]
        assert atlas_module.orientation_code(name) == recorded["orientation"] == "asr"
        assert atlas.metadata["description"] == recorded["description"]
        assert atlas.metadata["citation"] == recorded["citation"]

    def test_both_hold_the_same_structures(self):
        enhanced = atlas_module.get_atlas(ENHANCED).structures
        warped = atlas_module.get_atlas(WARPED).structures
        assert sorted(enhanced) == sorted(warped)
        assert all(enhanced[i]["acronym"] == warped[i]["acronym"] for i in enhanced)

    @pytest.mark.parametrize("name", NEW_ATLASES)
    def test_a_region_is_found_at_its_atlas_coordinates(self, handoff, name):
        """(a) the label at each test point's atlas µm."""
        for point in handoff["test_points"]:
            assert _acronym(name, point["atlas_um_ap_ml_dv"][name]) == (
                point["label_at_atlas_um"][name]), point["acronym"]

    @pytest.mark.parametrize("name", NEW_ATLASES)
    def test_typed_coordinates_land_where_recorded(self, handoff, name):
        """(b) typed from bregma, through the entry, the way the GUI does it."""
        for point in handoff["test_points"]:
            landed = _typed_to_atlas_um(name, point["typed_um_ap_ml_dv"])
            assert _acronym(name, landed) == point["from_typed_coordinates"][name], (
                point["acronym"])

    def test_typed_coordinates_are_exact_on_the_warped_atlas(self, handoff):
        """Every point's typed coordinates are in the point's own region."""
        points = handoff["test_points"]
        assert len(points) == 18
        for point in points:
            landed = _typed_to_atlas_um(WARPED, point["typed_um_ap_ml_dv"])
            assert _acronym(WARPED, landed) == point["acronym"]
            # No warp: the typed coordinate is the atlas coordinate, up to bregma.
            assert landed == pytest.approx(point["atlas_um_ap_ml_dv"][WARPED], abs=0.51)

    def test_typed_coordinates_are_an_estimate_on_the_mri_shaped_atlas(self, handoff):
        """15 of the 18 land in their own region: the cost of a linear entry."""
        points = handoff["test_points"]
        hits = [
            _acronym(ENHANCED, _typed_to_atlas_um(ENHANCED, p["typed_um_ap_ml_dv"])) == p["acronym"]
            for p in points
        ]
        assert sum(hits) == 15 and len(hits) == 18

    def test_the_warped_entry_is_the_bregma_of_its_manifest(self):
        """(c) by construction: the origin of the grid's axes."""
        manifest = atlas_module.get_atlas(WARPED).metadata
        entry = atlas_module.reference_params(WARPED)
        assert entry["bregma_um"] == tuple(manifest["bregma"]["um_ap_ml_dv"])
        i0, i1, i2 = manifest["bregma"]["index_i0_i1_i2"]
        res_ap, res_dv, res_ml = manifest["resolution"]
        assert entry["bregma_um"] == (i0 * res_ap, i2 * res_ml, i1 * res_dv)
        assert entry["defined"] is True
        assert AtlasWarp(
            bregma_um=entry["bregma_um"], ap_squish=entry["ap_squish"],
            ml_squish=entry["ml_squish"], dv_squish=entry["dv_squish"],
            tilt_deg=entry["tilt_deg"]).is_identity


class TestCalibration:
    """(d) the three entries against the calibration points."""

    def test_the_file_holds_what_the_handoff_says(self, handoff, points):
        typed_um, atlas_um = points
        assert len(typed_um) == handoff["calibration_points"]["n"]
        assert set(atlas_um) == {ENHANCED, WARPED, WAXHOLM}

    @pytest.mark.parametrize("name", [WARPED, ENHANCED, WAXHOLM])
    def test_the_error_of_each_entry_is_the_recorded_one(self, handoff, check, points, name):
        typed_um, atlas_um = points
        errors = check["entry_errors_mm"](
            atlas_module.reference_params(name), atlas_um[name], typed_um)
        measured = check["summarise_mm"](errors)
        recorded = handoff["calibration_points"]["expected_error_mm"][name]
        for key in ("median", "p95", "max"):
            assert measured[key] == pytest.approx(recorded[key], abs=RECORDED_MM), key

    def test_the_warped_atlas_has_no_error_at_all(self, check, points):
        typed_um, atlas_um = points
        errors = check["entry_errors_mm"](
            atlas_module.reference_params(WARPED), atlas_um[WARPED], typed_um)
        assert float(errors.max()) < 1e-9

    def test_the_waxholm_entry_it_replaces_was_far_worse(self, handoff, check, points):
        typed_um, atlas_um = points
        old = handoff["existing_atlas"]["entry_in_pixelmap_now"]
        measured = check["summarise_mm"](
            check["entry_errors_mm"](old, atlas_um[WAXHOLM], typed_um))
        recorded = handoff["calibration_points"]["expected_error_mm"][
            f"{WAXHOLM} (PixelMap's entry now)"]
        for key in ("median", "p95", "max"):
            assert measured[key] == pytest.approx(recorded[key], abs=RECORDED_MM), key
        new = check["summarise_mm"](check["entry_errors_mm"](
            atlas_module.reference_params(WAXHOLM), atlas_um[WAXHOLM], typed_um))
        assert new["median"] < measured["median"] / 4

    def test_copying_the_symmetric_atlas_entry_onto_waxholm_would_be_wrong(self, check, points):
        """Why the two do not share one entry: 0.5 mm median instead of 0.2."""
        typed_um, atlas_um = points
        copied = check["summarise_mm"](check["entry_errors_mm"](
            atlas_module.reference_params(ENHANCED), atlas_um[WAXHOLM], typed_um))
        own = check["summarise_mm"](check["entry_errors_mm"](
            atlas_module.reference_params(WAXHOLM), atlas_um[WAXHOLM], typed_um))
        assert copied["median"] == pytest.approx(0.51, abs=0.01)
        assert own["median"] == pytest.approx(0.21, abs=0.01)

    @pytest.mark.parametrize("name", [ENHANCED, WAXHOLM])
    def test_a_free_fit_returns_the_waxholm_entries_within_rounding(self, check, points, name):
        typed_um, atlas_um = points
        fit = check["fit_reference"](atlas_um[name], typed_um)
        entry = atlas_module.reference_params(name)
        assert fit["tilt_deg"] == pytest.approx(4.9, abs=0.1)
        assert (fit["ap_squish"], fit["ml_squish"], fit["dv_squish"]) == pytest.approx(
            (1.00, 0.96, 0.94), abs=0.01)
        assert check["disagreements"](entry, fit) == []
        # Rounding the fit into the entry costs next to nothing.
        fitted = check["summarise_mm"](check["entry_errors_mm"](fit, atlas_um[name], typed_um))
        stated = check["summarise_mm"](check["entry_errors_mm"](entry, atlas_um[name], typed_um))
        assert stated["median"] - fitted["median"] < 0.005

    def test_a_free_fit_returns_the_warped_entry_exactly(self, check, points):
        typed_um, atlas_um = points
        fit = check["fit_reference"](atlas_um[WARPED], typed_um)
        assert fit["tilt_deg"] == pytest.approx(0.0, abs=1e-3)
        assert (fit["ap_squish"], fit["ml_squish"], fit["dv_squish"]) == pytest.approx(
            (1.0, 1.0, 1.0), abs=1e-6)
        assert fit["bregma_um"] == pytest.approx(
            atlas_module.reference_params(WARPED)["bregma_um"], abs=0.01)

    def test_the_script_passes_on_the_handoff(self, check, capsys):
        assert check["main"]([str(HANDOFF / "calibration_points.csv")]) == 0
        out = capsys.readouterr().out
        assert out.count("ok: the entry is the fit, within rounding") == 3
        assert "DIFFERS" not in out


class TestTheWaxholmAtlasItself:
    """(a) and (b) on ``whs_sd_rat_39um``, when it is already on this machine."""

    @pytest.fixture(autouse=True)
    def _already_downloaded(self):
        _reset_atlas_caches()
        if not atlas_module.is_downloaded(WAXHOLM):
            pytest.skip(f"{WAXHOLM} is not downloaded; this test downloads nothing")
        yield
        _reset_atlas_caches()

    def test_a_region_is_found_at_its_atlas_coordinates(self, handoff):
        for point in handoff["test_points"]:
            assert _acronym(WAXHOLM, point["atlas_um_ap_ml_dv"][WAXHOLM]) == (
                point["label_at_atlas_um"][WAXHOLM]), point["acronym"]

    def test_typed_coordinates_land_where_recorded(self, handoff):
        for point in handoff["test_points"]:
            landed = _typed_to_atlas_um(WAXHOLM, point["typed_um_ap_ml_dv"])
            assert _acronym(WAXHOLM, landed) == point["from_typed_coordinates"][WAXHOLM], (
                point["acronym"])
