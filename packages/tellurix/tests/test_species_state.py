"""A species' own layer state: weighted by its amount, used only for its lines."""

import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest

from tellurix import AtmosphereProfile, ExoJAXOpacityBackend, TelluricModel, TelluricParameters
from tellurix.io import load_atmosphere_csv
from tellurix.lblrtm import LBLRTMRunConfig, write_tape5
from tellurix.model import LinearizedOpacityBackend
from tellurix.site_profile import EPOCH_DRY_VMR, build_site_profile, weighted_layers, write_profile_csv

from test_direct import _water_database

SITE = dict(surface_pressure_hpa=780.0, surface_temperature_k=285.0, site_altitude_km=2.0,
            lapse_rate_k_km=6.5, tropopause_temperature_k=215.0, water_scale_height_km=2.0,
            stratospheric_water_vmr=4.0e-6, precipitable_water_mm=4.0,
            dry_vmr=EPOCH_DRY_VMR["2020"])


def _fine(water):
    height = np.linspace(0.0, 30.0, 30001)
    temperature = np.maximum(285.0 - 6.5 * height, 215.0)
    pressure = 780.0 * np.exp(-height / 7.5)
    return height, pressure, temperature, water(height)


def test_a_constant_mixing_ratio_has_the_air_weighted_state():
    layers = weighted_layers(*_fine(lambda h: np.full_like(h, 3.0e-3)), {"CO2": 4.0e-4}, 2.0,
                             (0.0, 1.0, 3.0, 8.0, 30.0), absorber_weighted=("H2O", "CO2"))
    for species in ("H2O", "CO2"):
        np.testing.assert_allclose(layers[f"pressure_bar_{species}"], layers["pressure_bar"],
                                   rtol=1e-12)
        np.testing.assert_allclose(layers[f"temperature_k_{species}"], layers["temperature_k"],
                                   rtol=1e-12)


def test_water_that_falls_off_faster_than_air_sits_lower_and_warmer():
    layers = weighted_layers(*_fine(lambda h: 8.0e-3 * np.exp(-h / 2.0) + 4.0e-6), {"CO2": 4.0e-4},
                             2.0, (0.0, 1.0, 3.0, 8.0, 30.0), absorber_weighted=("h2o",))
    own_p, air_p = layers["pressure_bar_H2O"], layers["pressure_bar"]
    assert np.all(own_p > air_p)
    assert np.all(own_p > layers["pressure_top_bar"]) and np.all(own_p < layers["pressure_bottom_bar"])
    # Every layer spans a temperature drop with height, the top one the tropopause.
    assert np.all(layers["temperature_k_H2O"] > layers["temperature_k"])
    # The amounts do not move.
    plain = weighted_layers(*_fine(lambda h: 8.0e-3 * np.exp(-h / 2.0) + 4.0e-6), {"CO2": 4.0e-4},
                            2.0, (0.0, 1.0, 3.0, 8.0, 30.0))
    np.testing.assert_array_equal(layers["H2O"], plain["H2O"])


def test_an_absorber_weighted_state_is_its_amount_weighted_mean():
    height, pressure, temperature, water = _fine(lambda h: 8.0e-3 * np.exp(-h / 2.0))
    layers = weighted_layers(height, pressure, temperature, water, {}, 2.0, (0.0, 2.0, 30.0),
                             absorber_weighted=("H2O",))
    inside = height <= 2.0
    weight = (pressure / temperature * water)[inside]
    expected = np.trapezoid(weight * pressure[inside], height[inside]) / np.trapezoid(weight, height[inside])
    np.testing.assert_allclose(layers["pressure_bar_H2O"][-1] * 1000.0, expected, rtol=1e-8)


def test_an_unknown_absorber_and_centre_layering_are_refused():
    with pytest.raises(ValueError, match="no CH4"):
        weighted_layers(*_fine(lambda h: np.full_like(h, 1e-3)), {"CO2": 4e-4}, 2.0, (0.0, 30.0),
                        absorber_weighted=("CH4",))
    with pytest.raises(ValueError, match="weighted"):
        build_site_profile(**SITE, layering="centre", absorber_weighted=("H2O",))


def test_the_state_survives_a_csv_round_trip(tmp_path):
    layers = build_site_profile(**SITE, absorber_weighted=("H2O",))
    write_profile_csv(tmp_path / "p.csv", layers, ["test"])
    profile = load_atmosphere_csv(tmp_path / "p.csv")
    assert "PRESSURE_BAR_H2O" not in profile.vmr and "H2O" in profile.vmr
    assert profile.has_species_state
    np.testing.assert_allclose(profile.line_pressure_bar("H2O"), layers["pressure_bar_H2O"], rtol=1e-7)
    np.testing.assert_allclose(profile.line_temperature_k("h2o"), layers["temperature_k_H2O"],
                               rtol=1e-7)
    # Every other species keeps the shared state.
    np.testing.assert_array_equal(profile.line_pressure_bar("CO2"), profile.pressure_layer_bar)
    np.testing.assert_array_equal(profile.line_temperature_k("CO2"), profile.temperature_k)


def _profile(**kwargs):
    base = dict(pressure_edges_bar=[0.1, 0.5, 1.0], temperature_k=[240.0, 280.0],
                altitude_km=[10.0, 2.0], vmr={"H2O": [2.0e-4, 5.0e-3], "O2": [0.21, 0.21]},
                mean_pressure_bar=[0.3, 0.75])
    return AtmosphereProfile(**{**base, **kwargs})


@pytest.mark.parametrize("kwargs,match", [
    (dict(species_pressure_bar={"H2O": [0.3, 0.8]}), "same species"),
    (dict(species_pressure_bar={"H2O": [0.3, 1.2]}, species_temperature_k={"H2O": [240, 280]}),
     "between"),
    (dict(species_pressure_bar={"H2O": [0.3, 0.8]}, species_temperature_k={"H2O": [240, -1]}),
     "positive"),
    (dict(species_pressure_bar={"H2O": [0.3, 0.8]}, species_temperature_k={"H2O": [240, 281]},
          mean_pressure_bar=None), "mean_pressure_bar"),
])
def test_an_invalid_state_is_refused(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _profile(**kwargs)


def test_a_subset_without_the_species_drops_its_state():
    profile = _profile(species_pressure_bar={"h2o": [0.3, 0.8]}, species_temperature_k={"H2O": [241, 282]})
    assert profile.has_species_state
    subset = dataclasses.replace(profile, vmr={"O2": profile.vmr["O2"]})
    assert not subset.has_species_state


def _backend():
    grid = np.geomspace(4995.0, 5005.0, 801)
    backend = ExoJAXOpacityBackend.prepare({"H2O": _water_database(), "O2": _water_database()},
                                           grid, methods="direct_sparse")
    return backend, grid


def test_the_backend_evaluates_each_species_at_its_own_state():
    backend, _ = _backend()
    shared_t, shared_p = jnp.array([240.0, 280.0]), jnp.array([0.3, 0.75])
    own_t, own_p = jnp.array([241.0, 282.0]), jnp.array([0.31, 0.8])
    partial = {"H2O": jnp.array([1e-4, 4e-3]), "O2": jnp.array([0.06, 0.16])}
    mixed = backend.cross_sections({"H2O": own_t, "O2": shared_t}, {"H2O": own_p, "O2": shared_p},
                                   partial)
    at_own = backend.cross_sections(own_t, own_p, partial)
    at_shared = backend.cross_sections(shared_t, shared_p, partial)
    np.testing.assert_array_equal(mixed["H2O"], at_own["H2O"])
    np.testing.assert_array_equal(mixed["O2"], at_shared["O2"])
    assert not np.allclose(at_own["H2O"], at_shared["H2O"], rtol=1e-3, atol=0.0)


def _parameters():
    return TelluricParameters(log_column_scales={"H2O": 0.1}, velocity_kms=0.0,
                              wavelength_stretch=0.0, lsf_sigma_kms=3.0,
                              continuum_coeffs=jnp.zeros(1), log_jitter=-9.0)


def test_a_species_state_equal_to_the_shared_one_changes_nothing():
    backend, grid = _backend()
    plain = _profile()
    same = _profile(species_pressure_bar={"H2O": plain.pressure_layer_bar},
                    species_temperature_k={"H2O": plain.temperature_k})
    a = TelluricModel(plain, grid, backend).vertical_optical_depth(_parameters())
    b = TelluricModel(same, grid, backend).vertical_optical_depth(_parameters())
    np.testing.assert_allclose(b, a, rtol=1e-13, atol=0.0)


def test_the_model_puts_water_at_its_own_state_and_self_pressure():
    backend, grid = _backend()
    own_p, own_t = np.array([0.31, 0.8]), np.array([241.0, 282.0])
    profile = _profile(species_pressure_bar={"H2O": own_p}, species_temperature_k={"H2O": own_t})
    model = TelluricModel(profile, grid, backend)
    pieces = model.species_vertical_optical_depth(_parameters())
    # The same water evaluated with the shared state moved to water's own.
    moved = _profile(temperature_k=own_t, mean_pressure_bar=own_p)
    expected = TelluricModel(moved, grid, backend).species_vertical_optical_depth(_parameters())
    plain = TelluricModel(_profile(), grid, backend).species_vertical_optical_depth(_parameters())
    np.testing.assert_allclose(pieces["H2O"], expected["H2O"], rtol=1e-12)
    np.testing.assert_allclose(pieces["O2"], plain["O2"], rtol=1e-12)
    np.testing.assert_allclose(model.vertical_optical_depth(_parameters()),
                               pieces["H2O"] + pieces["O2"], rtol=1e-12)
    # The precomputed expansion is about water's own self-broadening pressure.
    precomputed = model.precompute_opacity(_parameters())
    assert isinstance(precomputed.opacity, LinearizedOpacityBackend)
    np.testing.assert_allclose(precomputed.opacity.reference_partial_pressure_bar["H2O"],
                               own_p * np.asarray(profile.vmr["H2O"]) * np.exp(0.1), rtol=1e-12)
    np.testing.assert_allclose(precomputed.vertical_optical_depth(_parameters()),
                               model.vertical_optical_depth(_parameters()), rtol=1e-9)


def test_lblrtm_refuses_a_profile_it_cannot_represent(tmp_path):
    profile = _profile(species_pressure_bar={"H2O": [0.31, 0.8]}, species_temperature_k={"H2O": [241, 282]})
    with pytest.raises(ValueError, match="one state per layer"):
        write_tape5(tmp_path / "TAPE5", profile, LBLRTMRunConfig(4995.0, 5005.0))
