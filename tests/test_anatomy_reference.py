"""Per-atlas reference params + the optional bregma→atlas transform.

Both are pure (no brainglobe needed): a name-keyed table and plain geometry.
"""

from __future__ import annotations

import numpy as np
import pytest

from pixelmap.anatomy.atlas import landmark_policy, reference_params
from pixelmap.anatomy.transform import bregma_to_atlas_um


def test_reference_params_matches_by_prefix():
    allen = reference_params("allen_mouse_10um")
    assert allen["bregma_um"] == (5200.0, 5705.0, 440.0)
    assert allen["ap_squish"] == 1.0  # no trusted estimate → default 1
    assert allen["ml_squish"] == 1.0
    assert allen["dv_squish"] == 0.885
    assert allen["tilt_deg"] == 13.0
    # every allen_mouse_* variant resolves to the same entry
    assert reference_params("allen_mouse_bluebrain_barrels_25um") is not None
    assert isinstance(allen["source"], str) and allen["source"]  # provenance text
    assert "defined" not in reference_params("allen_mouse_10um")  # Allen is an estimate

    # kim + ccfv2 are the same Allen adult template → Allen estimate transfers
    for name in ["kim_mouse_25um", "kim_mouse_isotropic_20um",
                 "ccfv2_mouse_25um", "ccfv2_fiber_mouse_25um",
                 "allen_mouse_bluebrain_barrels_10um"]:
        e = reference_params(name)
        assert e["bregma_um"] == (5200.0, 5705.0, 440.0)
        assert e["dv_squish"] == 0.885 and e["tilt_deg"] == 13.0

    # independent / per-age spaces → no estimate (user defines it)
    for name in ["azba_zfish_4um", "princeton_mouse_20um", "osten_mouse_25um",
                 "perens_lsfm_mouse_20um", "perens_stereotaxic_mri_mouse_25um",
                 "demba_allen_seg_dev_mouse_p14_25um", "ccfv2_dev_mouse_25um",
                 "kim_dev_mouse_idisco_10um"]:
        assert reference_params(name) is None


WHS_ENTRY = {"bregma_um": (14682.0, 10439.0, 2876.0), "ap_squish": 1.0,
             "ml_squish": 0.96, "dv_squish": 0.94, "tilt_deg": 4.9}
ENHANCED_ENTRY = {**WHS_ENTRY, "bregma_um": (14682.0, 9964.5, 2876.0)}
WARPED_ENTRY = {"bregma_um": (15210.0, 8989.5, 234.0), "ap_squish": 1.0,
                "ml_squish": 1.0, "dv_squish": 1.0, "tilt_deg": 0.0}


def _numbers(entry):
    return {key: entry[key] for key in WHS_ENTRY}


def test_the_waxholm_rats_share_one_fitted_entry():
    """39 µm, 78 µm (the entry is in µm) and the female rat registered into WHS."""
    for name in ["whs_sd_rat_39um", "whs_sd_rat_78um", "whs_sd_swc_female_rat_39um"]:
        rat = reference_params(name)
        assert _numbers(rat) == WHS_ENTRY
        # A fit to a registration of the stereotaxic frame, not a point the
        # atlas defines: the GUI must present it as an estimate.
        assert not rat.get("defined")
        assert "An estimate" in rat["source"]
        # The atlas's own published bregma is named for what it is.
        assert "Papp et al. 2014" in rat["source"]


def test_each_of_pixelmaps_rat_atlases_has_its_own_entry():
    enhanced = reference_params("rat_waxholm_enhanced_Beau2026")
    warped = reference_params("rat_waxholm_enhanced_warped_Beau2026")

    assert _numbers(enhanced) == ENHANCED_ENTRY
    assert not enhanced.get("defined")       # the same kind of fit as whs_sd
    assert "An estimate" in enhanced["source"]

    assert _numbers(warped) == WARPED_ENTRY  # drawn in the stereotaxic frame
    assert warped["defined"] is True
    assert "no tilt or scaling applies" in warped["source"]


def test_the_symmetric_atlas_does_not_share_the_waxholm_midline():
    """Same tilt, squish, AP and DV — but its mirror plane is not WHS's midline.

    rat_waxholm_enhanced_Beau2026 is drawn on a mirror-symmetrised copy of the
    Waxholm MRI: bregma's ML is on its mirror plane, between the two central
    voxels of a 512-voxel axis, while on the original grid the same tissue lies
    475 µm further along ML.  One entry for both would put every coordinate
    0.47 mm to one side.
    """
    enhanced = reference_params("rat_waxholm_enhanced_Beau2026")
    whs = reference_params("whs_sd_rat_39um")
    assert enhanced["bregma_um"][1] == 512 * 39.0 / 2 - 39.0 / 2 == 9964.5
    assert whs["bregma_um"][1] - enhanced["bregma_um"][1] == pytest.approx(475.0, abs=1.0)
    for key in ("ap_squish", "ml_squish", "dv_squish", "tilt_deg"):
        assert enhanced[key] == whs[key]
    assert (enhanced["bregma_um"][0], enhanced["bregma_um"][2]) == (
        whs["bregma_um"][0], whs["bregma_um"][2])


def test_the_warped_atlas_bregma_is_a_voxel_of_its_grid():
    """(AP, ML, DV) = voxel (390, 230.5, 6) × 39 µm: on the mirror plane in ML."""
    ap, ml, dv = reference_params("rat_waxholm_enhanced_warped_Beau2026")["bregma_um"]
    assert (ap / 39.0, ml / 39.0, dv / 39.0) == (390.0, 230.5, 6.0)
    assert ml == 462 * 39.0 / 2 - 39.0 / 2  # between the two central ML voxels


def test_a_full_name_wins_over_a_shorter_key_it_starts_with(monkeypatch):
    """``rat_waxholm_enhanced`` begins both names: neither may claim the other's entry.

    Holds whatever the order of the table, which a first-match-wins loop over
    it would not.
    """
    from pixelmap.anatomy import atlas as atlas_module

    table = atlas_module._ATLAS_REFERENCE
    short, long = "rat_waxholm_enhanced_Beau2026", "rat_waxholm_enhanced_warped_Beau2026"
    for order in (list(table), list(reversed(table))):
        monkeypatch.setattr(atlas_module, "_ATLAS_REFERENCE", {k: table[k] for k in order})
        assert reference_params(short)["bregma_um"] == ENHANCED_ENTRY["bregma_um"]
        assert reference_params(long)["bregma_um"] == WARPED_ENTRY["bregma_um"]

    # ... and among prefixes, the longest one the name starts with.
    monkeypatch.setattr(atlas_module, "_ATLAS_REFERENCE", {
        "some_rat": {"bregma_um": (1.0, 1.0, 1.0)},
        "some_rat_warped": {"bregma_um": (2.0, 2.0, 2.0)},
    })
    assert reference_params("some_rat_39um")["bregma_um"] == (1.0, 1.0, 1.0)
    assert reference_params("some_rat_warped_39um")["bregma_um"] == (2.0, 2.0, 2.0)
    assert reference_params("some_rat_warped")["bregma_um"] == (2.0, 2.0, 2.0)
    assert reference_params("another_rat") is None


def test_landmark_policy_names_the_species_landmark():
    # human + fish use the anterior commissure (AC-PC / fish-atlas zero)
    for name in ["allen_human_500um", "azba_zfish_4um", "mpin_zfish_1um",
                 "sju_cavefish_2um"]:
        assert landmark_policy(name) == "anterior commissure"
    # rodents (incl. non-Allen mice, vole, mole-rat) → bregma
    for name in ["osten_mouse_25um", "princeton_mouse_20um", "perens_lsfm_mouse_20um",
                 "australian_mouse_15um", "prairie_vole_25um", "african_molerat_20um",
                 "swc_female_rat_50um", "rat_waxholm_enhanced_Beau2026",
                 "rat_waxholm_enhanced_warped_Beau2026"]:
        assert landmark_policy(name) == "bregma"
    # cat → Horsley-Clarke interaural zero
    assert landmark_policy("csl_cat_500um") == "interaural"
    # no established stereotaxic landmark → user defines an origin
    for name in ["unam_axolotl_40um", "columbia_cuttlefish_50um", "allen_cord_20um"]:
        assert landmark_policy(name) is None


def test_origin_maps_to_bregma():
    b = (5200.0, 5705.0, 440.0)
    assert bregma_to_atlas_um((0, 0, 0), bregma_um=b, dv_squish=0.885, tilt_deg=5.0) == b


def test_ml_offset_adds_to_atlas_ml():
    out = bregma_to_atlas_um((0, 1000, 0), bregma_um=(5200.0, 5705.0, 440.0),
                             dv_squish=1.0, tilt_deg=0.0)
    assert out == (5200.0, 6705.0, 440.0)  # +ML = left = larger atlas ML


def test_dv_squish_stretches_depth():
    # 885 µm real depth at squish 0.885 → 1000 µm of atlas DV (no tilt)
    out = bregma_to_atlas_um((0, 0, 885), bregma_um=(0.0, 0.0, 0.0),
                             dv_squish=0.885, tilt_deg=0.0)
    assert out[2] == pytest.approx(1000.0)
    assert out[0] == 0.0


def test_nose_up_tilt_lifts_anterior_point_dorsally():
    out = bregma_to_atlas_um((1000, 0, 0), bregma_um=(0.0, 0.0, 0.0),
                             dv_squish=1.0, tilt_deg=5.0)
    theta = np.deg2rad(5.0)
    assert out[0] == pytest.approx(-1000 * np.cos(theta))  # anterior → smaller atlas AP
    assert out[2] == pytest.approx(-1000 * np.sin(theta))  # lifted dorsally (−DV)
