"""The well-mixed set at constant ratios, every AFGL gas, or only some gases shaped."""

import numpy as np
import pytest

from tellurix.site_profile import (
    EPOCH_DRY_VMR, afgl_dry_vmr, build_site_profile, epoch_dry_vmr,
)

ALTITUDE = np.linspace(2.0, 32.0, 61)
SITE = dict(surface_pressure_hpa=768.5, surface_temperature_k=281.1, site_altitude_km=2.36,
            lapse_rate_k_km=6.5, tropopause_temperature_k=216.65, water_scale_height_km=2.0,
            stratospheric_water_vmr=5.0e-6, precipitable_water_mm=4.0)


def test_without_a_model_it_is_the_constant_set():
    assert epoch_dry_vmr("2020") is EPOCH_DRY_VMR["2020"]


def test_a_model_alone_carries_every_afgl_gas():
    every = epoch_dry_vmr("1990", "midlatitude_winter")(ALTITUDE)
    expected = afgl_dry_vmr("midlatitude_winter", ALTITUDE, "1990")
    assert every.keys() == expected.keys()
    for name in expected:
        np.testing.assert_array_equal(every[name], expected[name])


def test_an_empty_selection_is_the_constant_set():
    assert epoch_dry_vmr("2020", "midlatitude_winter", []) is EPOCH_DRY_VMR["2020"]


def test_only_the_named_gases_take_the_afgl_shape():
    shaped = epoch_dry_vmr("2020", "midlatitude_winter", ["ch4", "N2O"])(ALTITUDE)
    afgl = afgl_dry_vmr("midlatitude_winter", ALTITUDE, "2020")
    assert shaped.keys() == EPOCH_DRY_VMR["2020"].keys()
    for name in ("CH4", "N2O"):
        np.testing.assert_array_equal(shaped[name], afgl[name])
    for name in ("CO2", "CO", "O2"):
        np.testing.assert_array_equal(shaped[name], EPOCH_DRY_VMR["2020"][name])
    # Methane falls off above the tropopause; a constant cannot.
    assert shaped["CH4"][-1] < 0.8 * shaped["CH4"][0]


@pytest.mark.parametrize("model,species,match", [
    (None, ["CH4"], "needs an afgl_model"),
    ("midlatitude_winter", ["XYZ"], "no AFGL profile"),
    ("midlatitude_winter", ["H2O"], "no AFGL profile"),
    ("arctic", ["CH4"], "unknown AFGL model"),
])
def test_a_bad_request_is_refused(model, species, match):
    with pytest.raises(ValueError, match=match):
        epoch_dry_vmr("2020", model, species)


def test_a_site_profile_with_shaped_methane():
    constant = build_site_profile(**SITE, dry_vmr=EPOCH_DRY_VMR["2020"])
    empty = build_site_profile(**SITE, dry_vmr=epoch_dry_vmr("2020", "midlatitude_winter", []))
    shaped = build_site_profile(**SITE, dry_vmr=epoch_dry_vmr("2020", "midlatitude_winter",
                                                             ["CH4", "N2O"]))
    for name in constant:
        np.testing.assert_array_equal(empty[name], constant[name])
    # Untouched gases and the atmosphere are identical; only CH4 and N2O move.
    for name in ("CO2", "CO", "O2", "H2O", "temperature_k", "pressure_bar"):
        np.testing.assert_allclose(shaped[name], constant[name], rtol=1e-12)
    top, bottom = 0, -1  # layers run top-down
    assert shaped["CH4"][top] < 0.8 * constant["CH4"][top]
    np.testing.assert_allclose(shaped["CH4"][bottom], constant["CH4"][bottom], rtol=0.03)
