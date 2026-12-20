import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tellurix.fit import _ParameterCodec

from tellurix import (
    NegativeOpacityError,
    ArrayOpacityBackend,
    BoxcarFTSInstrumentProfile,
    AtmosphereProfile,
    SpectralOrder,
    ReferenceWaterContinuum,
    LBLRTMOpticalDepthCorrection,
    LinearizedOpacityBackend,
    MTCKDWaterContinuum,
    OrderObjective,
    TelluricModel,
    TelluricParameters,
    fit_order,
    fit_orders,
    constant_velocity_grid,
    trim_wavenumber_grid,
)


def make_model():
    nu = np.geomspace(4300.0, 4310.0, 512)
    profile = AtmosphereProfile(
        pressure_edges_bar=[0.1, 0.5, 1.0],
        temperature_k=[240.0, 280.0],
        altitude_km=[10.0, 2.0],
        vmr={"H2O": [2.0e-4, 5.0e-3]},
    )
    line = np.exp(-0.5 * ((nu - 4305.0) / 0.035) ** 2) * 2.0e-23
    opacity = ArrayOpacityBackend({"H2O": np.vstack([line, 1.1 * line])})
    return TelluricModel(profile, nu, opacity), nu


def test_igrins_grid_is_padded_and_oversampled():
    grid = constant_velocity_grid(2200.0, 2220.0)
    assert grid[0] <= 1.0e7 / 2220.0 - 25.0
    assert grid[-1] >= 1.0e7 / 2200.0 + 25.0
    velocity_step = np.diff(np.log(grid)) * 299792.458
    np.testing.assert_allclose(velocity_step, velocity_step[0], rtol=1e-9)
    assert velocity_step[0] <= 299792.458 / 45000.0 / 4.0


def params(scale=0.0, sigma=2.8):
    return TelluricParameters(
        log_column_scales={"H2O": scale},
        velocity_kms=0.0,
        wavelength_stretch=0.0,
        lsf_sigma_kms=sigma,
        continuum_coeffs=jnp.array([0.0, 0.0, 0.0]),
        log_jitter=np.log(1.0e-4),
    )


def test_transmission_matches_column_sum_and_airmass():
    model, _ = make_model()
    actual = np.asarray(model.transmission(params(), zenith_angle_deg=60.0))
    xs = model.opacity.values["H2O"]
    absorber_column = model.profile.air_column_cm2 * model.profile.vmr["H2O"]
    expected = np.exp(-np.sum(xs * absorber_column[:, None], axis=0) / 0.5)
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)


def test_column_scale_gradient_is_finite_and_has_expected_sign():
    model, _ = make_model()

    def line_flux(log_scale):
        return jnp.min(model.transmission(params(log_scale)))

    derivative = jax.grad(line_flux)(jnp.asarray(0.0))
    assert jnp.isfinite(derivative)
    assert derivative < 0.0


def test_model_gradient_matches_central_difference():
    model, nu = make_model()
    wavelength = np.linspace(1.0e7 / nu[-30], 1.0e7 / nu[30], 70)
    order = SpectralOrder(wavelength, np.ones(70), np.full(70, 0.01))

    def statistic(vector):
        parameters = TelluricParameters(
            {"H2O": vector[0]},
            vector[1],
            vector[2],
            vector[3],
            vector[4:6],
            np.log(1.0e-4),
        )
        weights = jnp.linspace(0.5, 1.5, wavelength.size)
        return jnp.sum(weights * model.predict(order, parameters))

    point = np.asarray([0.15, 0.31, 1.7e-5, 3.1, 0.02, -0.01])
    steps = np.asarray([1e-5, 1e-4, 1e-8, 1e-4, 1e-5, 1e-5])
    automatic = np.asarray(jax.grad(statistic)(jnp.asarray(point)))
    finite = np.empty_like(point)
    for index, step in enumerate(steps):
        delta = np.zeros_like(point)
        delta[index] = step
        finite[index] = (float(statistic(point + delta)) - float(statistic(point - delta))) / (2.0 * step)
    np.testing.assert_allclose(automatic, finite, rtol=1.0e-4, atol=2.0e-7)


def test_water_continuum_uses_linear_foreign_and_quadratic_self_scaling():
    model, nu = make_model()
    shape = (2, len(nu))
    continuum = ReferenceWaterContinuum(
        reference_vmr=model.profile.vmr["H2O"],
        self_optical_depth=np.full(shape, 0.01),
        foreign_optical_depth=np.full(shape, 0.02),
    )
    continuum_model = TelluricModel(
        model.profile,
        np.asarray(model.wavenumber_cm1),
        ArrayOpacityBackend({"H2O": np.zeros(shape)}),
        continuum=continuum,
    )
    actual_tau = -np.log(np.asarray(continuum_model.transmission(params(np.log(2.0)))))
    np.testing.assert_allclose(actual_tau, 2 * (0.01 * 4.0 + 0.02 * 2.0))


def test_runtime_mt_ckd_matches_reference_formula_and_is_differentiable():
    model, nu = make_model()
    coefficient_nu = np.arange(4250.0, 4370.0, 10.0)
    self_ref = 2.0e-28 * (1.0 + 1.0e-4 * (coefficient_nu - 4300.0))
    foreign_ref = 3.0e-28 * (1.0 + 2.0e-4 * (coefficient_nu - 4300.0))
    exponent = np.full_like(coefficient_nu, 4.2)
    continuum = MTCKDWaterContinuum(
        nu, coefficient_nu, self_ref, foreign_ref, exponent
    )
    continuum_model = TelluricModel(
        model.profile,
        nu,
        ArrayOpacityBackend({"H2O": np.zeros((2, len(nu)))}),
        continuum=continuum,
        accuracy_mode="mt_ckd",
    )

    actual_tau = -np.log(np.asarray(continuum_model.transmission(params())))
    pressure_hpa = 0.5 * (
        model.profile.pressure_edges_bar[:-1] + model.profile.pressure_edges_bar[1:]
    ) * 1000.0
    temperature = model.profile.temperature_k
    water = model.profile.vmr["H2O"]
    radiation = nu[None, :] * np.tanh(
        0.5 * nu[None, :] * 1.4387752 / temperature[:, None]
    )
    density = pressure_hpa / 1013.0 * 296.0 / temperature
    expected_self_ref = np.interp(nu, coefficient_nu, self_ref)
    expected_foreign_ref = np.interp(nu, coefficient_nu, foreign_ref)
    cross_section = (
        expected_self_ref[None, :]
        * (296.0 / temperature[:, None]) ** 4.2
        * water[:, None]
        + expected_foreign_ref[None, :] * (1.0 - water[:, None])
    ) * density[:, None] * radiation
    expected_tau = np.sum(
        cross_section * (model.profile.air_column_cm2 * water)[:, None], axis=0
    )
    np.testing.assert_allclose(actual_tau, expected_tau, rtol=2.0e-12, atol=2.0e-12)

    derivative = jax.grad(
        lambda scale: jnp.sum(continuum_model.transmission(params(scale)))
    )(jnp.asarray(0.0))
    assert jnp.isfinite(derivative)
    assert derivative < 0.0


def test_lblrtm_corrected_mode_scales_continuum_and_line_residuals(tmp_path):
    model, nu = make_model()
    layers, samples = 2, len(nu)
    correction = LBLRTMOpticalDepthCorrection(
        wavenumber_cm1=nu,
        pressure_layer_bar=model.profile.pressure_layer_bar,
        temperature_k=model.profile.temperature_k,
        air_column_cm2=model.profile.air_column_cm2,
        reference_vmr=model.profile.vmr,
        water_self_optical_depth=np.full(samples, 0.01),
        water_foreign_optical_depth=np.full(samples, 0.02),
        reference_background_optical_depth=np.zeros(samples),
        line_residual_optical_depth={"H2O": np.full(samples, -0.003)},
    )
    path = tmp_path / "correction.npz"
    correction.save(path)
    correction = LBLRTMOpticalDepthCorrection.load(path)
    corrected = TelluricModel(
        model.profile, nu, model.opacity,
        accuracy_mode="lblrtm_corrected", correction=correction,
    )
    scale = 2.0
    parameters = params(np.log(scale))
    fast_tau = -np.log(np.asarray(model.transmission(parameters)))
    corrected_tau = -np.log(np.asarray(corrected.transmission(parameters)))
    expected_extra = 0.01 * scale**2 + 0.02 * scale - 0.003 * scale
    np.testing.assert_allclose(corrected_tau - fast_tau, expected_extra, rtol=2e-12, atol=2e-12)
    derivative = jax.grad(
        lambda log_scale: jnp.sum(corrected.transmission(params(log_scale)))
    )(jnp.asarray(np.log(scale)))
    assert jnp.isfinite(derivative)

    physics = TelluricModel(
        model.profile, nu, model.opacity,
        accuracy_mode="mt_ckd", correction=correction,
    )
    physics_tau = -np.log(np.asarray(physics.transmission(parameters)))
    expected_mt_ckd = 0.01 * scale**2 + 0.02 * scale
    np.testing.assert_allclose(
        physics_tau - fast_tau, expected_mt_ckd, rtol=2e-12, atol=2e-12
    )
    assert physics.species == model.opacity.species


def test_lblrtm_corrected_mode_requires_matching_correction():
    model, nu = make_model()
    with np.testing.assert_raises(ValueError):
        TelluricModel(model.profile, nu, model.opacity, accuracy_mode="lblrtm_corrected")
    with np.testing.assert_raises(ValueError):
        TelluricModel(model.profile, nu, model.opacity, accuracy_mode="mt_ckd")
    with np.testing.assert_raises(ValueError):
        TelluricModel(model.profile, nu, model.opacity, accuracy_mode="unknown")


def test_pressure_shifted_correction_rejects_unshifted_backend(tmp_path):
    model, nu = make_model()
    samples = len(nu)
    correction = LBLRTMOpticalDepthCorrection(
        wavenumber_cm1=nu,
        pressure_layer_bar=model.profile.pressure_layer_bar,
        temperature_k=model.profile.temperature_k,
        air_column_cm2=model.profile.air_column_cm2,
        reference_vmr=model.profile.vmr,
        water_self_optical_depth=np.zeros(samples),
        water_foreign_optical_depth=np.zeros(samples),
        reference_background_optical_depth=np.zeros(samples),
        line_residual_optical_depth={"H2O": np.zeros(samples)},
        requires_pressure_shift=True,
    )
    path = tmp_path / "shifted.npz"
    correction.save(path)
    loaded = LBLRTMOpticalDepthCorrection.load(path)
    assert loaded.requires_pressure_shift
    with np.testing.assert_raises_regex(ValueError, "pressure-shifted opacity backend"):
        TelluricModel(
            model.profile, nu, model.opacity,
            accuracy_mode="lblrtm_corrected", correction=loaded,
        )



def test_prediction_applies_lsf_sampling_and_positive_continuum():
    model, nu = make_model()
    wavelength = np.linspace(1.0e7 / nu[-20], 1.0e7 / nu[20], 80)
    order = SpectralOrder(wavelength, np.ones(80), np.full(80, 0.01))
    predicted = np.asarray(model.predict(order, params()))
    assert predicted.shape == wavelength.shape
    assert np.all(np.isfinite(predicted))
    assert np.all(predicted > 0.0)
    assert np.min(predicted) < 1.0


def test_fit_recovers_injected_water_column():
    model, nu = make_model()
    wavelength = np.linspace(1.0e7 / nu[-20], 1.0e7 / nu[20], 100)
    blank = SpectralOrder(wavelength, np.ones(100), np.full(100, 0.002))
    truth = params(scale=0.3)
    flux = np.asarray(model.predict(blank, truth))
    order = SpectralOrder(wavelength, flux, np.full(100, 0.002))
    fixed = 1.0e-12
    bounds = {
        "H2O": (-1.0, 1.0),
        "velocity_kms": (-fixed, fixed),
        "wavelength_stretch": (-fixed, fixed),
        "lsf_sigma_kms": (2.8 - fixed, 2.8 + fixed),
        "continuum_0": (-fixed, fixed),
        "continuum_1": (-fixed, fixed),
        "continuum_2": (-fixed, fixed),
        "log_jitter": (np.log(1.0e-4) - fixed, np.log(1.0e-4) + fixed),
    }
    result = fit_order(model, order, params(scale=0.0), bounds)
    assert result.success
    assert abs(float(result.parameters.log_column_scales["H2O"]) - 0.3) < 2.0e-3


def test_fit_converges_with_small_uncertainties_and_exact_fixed_bounds():
    """A success result must not stop far from a clear, noiseless optimum."""
    model, nu = make_model()
    wavelength = np.linspace(1.0e7 / nu[-20], 1.0e7 / nu[20], 160)
    blank = SpectralOrder(wavelength, np.ones(160), np.full(160, 1.0e-3))
    truth = TelluricParameters(
        {"H2O": 0.2}, 0.4, 0.0, 3.0, jnp.array([0.01, 0.0, 0.0]), np.log(1.0e-5)
    )
    flux = np.asarray(model.predict(blank, truth))
    order = SpectralOrder(wavelength, flux, np.full(160, 1.0e-3))
    initial = params(scale=0.0)
    bounds = {
        "H2O": (-1.0, 1.0),
        "velocity_kms": (-3.0, 3.0),
        "wavelength_stretch": (0.0, 0.0),
        "lsf_sigma_kms": (1.0, 5.0),
        "continuum_0": (-0.1, 0.1),
        "continuum_1": (0.0, 0.0),
        "continuum_2": (0.0, 0.0),
        "log_jitter": (np.log(1.0e-5), np.log(1.0e-5)),
    }

    result = fit_order(model, order, initial, bounds)

    assert result.success, result.message
    recovered = np.asarray(
        [result.parameters.log_column_scales["H2O"], result.parameters.velocity_kms,
         result.parameters.lsf_sigma_kms, result.parameters.continuum_coeffs[0]]
    )
    error = np.abs(recovered - np.asarray([0.2, 0.4, 3.0, 0.01]))
    assert np.all(error <= np.asarray([1.0e-6, 1.0e-5, 1.0e-5, 1.0e-7])), (recovered, error)
    assert result.covariance.shape == (8, 8)
    np.testing.assert_array_equal(result.covariance[[2, 5, 6, 7]], 0.0)
    variance = order.uncertainty**2 + np.exp(2.0 * truth.log_jitter)
    expected_objective = 0.5 * np.sum(
        (order.flux - result.model_flux) ** 2 / variance + np.log(variance)
    )
    np.testing.assert_allclose(result.objective, expected_objective, rtol=1.0e-12)


def flat_model():
    """A model with no absorption, so only the source and instrument act."""
    nu = np.geomspace(4300.0, 4310.0, 512)
    profile = AtmosphereProfile(
        pressure_edges_bar=[0.1, 0.5, 1.0],
        temperature_k=[240.0, 280.0],
        altitude_km=[10.0, 2.0],
        vmr={"H2O": [2.0e-4, 5.0e-3]},
    )
    opacity = ArrayOpacityBackend({"H2O": np.zeros((2, len(nu)))})
    return TelluricModel(profile, nu, opacity), nu


def source_with_dip(nu, center_cm1, width_cm1=0.02, depth=0.5):
    return 1.0 - depth * np.exp(-0.5 * ((nu - center_cm1) / width_cm1) ** 2)


def test_shift_log_uniform_reproduces_the_analytic_sample_shift():
    model, nu = make_model()
    # Catmull-Rom is exact for a linear function, so the recovered offset is
    # the shift itself rather than an interpolation artefact.
    values = jnp.asarray(1.0 + 0.001 * np.arange(nu.size))
    velocity = 12.0
    shifted = np.asarray(model._shift_log_uniform(values, jnp.asarray(velocity)))
    expected_samples = np.log1p(velocity / 299792.458) * (299792.458 / model.velocity_step_kms)
    interior = slice(10, -10)
    expected = 1.0 + 0.001 * (np.arange(nu.size) + expected_samples)
    np.testing.assert_allclose(shifted[interior], expected[interior], rtol=0.0, atol=1e-10)


def test_model_grid_source_resolves_structure_the_pixel_grid_cannot():
    """A stellar line falling between two pixels still reaches them via the LSF.

    The pixel-grid hook has to sample the source at the pixels themselves, so
    such a line is lost before the convolution ever sees it.
    """
    nu = np.geomspace(4300.0, 4310.0, 4096)
    profile = AtmosphereProfile(
        pressure_edges_bar=[0.1, 0.5, 1.0],
        temperature_k=[240.0, 280.0],
        altitude_km=[10.0, 2.0],
        vmr={"H2O": [2.0e-4, 5.0e-3]},
    )
    model = TelluricModel(profile, nu, ArrayOpacityBackend({"H2O": np.zeros((2, nu.size))}))
    wavelength = np.linspace(1.0e7 / nu[-40], 1.0e7 / nu[40], 40)
    between = 0.5 * (wavelength[19] + wavelength[20])
    narrow = source_with_dip(nu, 1.0e7 / between, width_cm1=0.03, depth=0.5)

    on_model_grid = SpectralOrder(
        wavelength, np.ones(40), np.full(40, 1e-3), source_flux_model_grid=narrow
    )
    at_pixels = np.interp(1.0e7 / wavelength[::-1], nu, narrow)[::-1]
    on_pixel_grid = SpectralOrder(wavelength, np.ones(40), np.full(40, 1e-3), source_flux=at_pixels)

    fine = np.asarray(model.predict(on_model_grid, params(sigma=8.0)))
    blunt = np.asarray(model.predict(on_pixel_grid, params(sigma=8.0)))
    assert 1.0 - fine.min() > 5.0 * (1.0 - blunt.min())


def test_source_flux_and_model_grid_source_are_exclusive():
    with pytest.raises(ValueError, match="not both"):
        SpectralOrder(
            np.linspace(2000.0, 2001.0, 16),
            np.ones(16),
            np.full(16, 1e-3),
            source_flux=np.ones(16),
            source_flux_model_grid=np.ones(16),
        )


def test_model_grid_source_must_match_the_model_grid():
    model, nu = make_model()
    wavelength = np.linspace(1.0e7 / nu[-30], 1.0e7 / nu[30], 60)
    order = SpectralOrder(
        wavelength, np.ones(60), np.full(60, 1e-3), source_flux_model_grid=np.ones(nu.size - 1)
    )
    with pytest.raises(ValueError, match="must match the model wavenumber grid"):
        model.predict(order, params())


def test_stellar_velocity_moves_the_star_and_not_the_atmosphere():
    star, nu = flat_model()
    wavelength = np.linspace(1.0e7 / nu[-40], 1.0e7 / nu[40], 200)
    order = SpectralOrder(
        wavelength, np.ones(200), np.full(200, 1e-3),
        source_flux_model_grid=source_with_dip(nu, 4305.0),
    )
    velocity = 40.0
    at_rest = np.asarray(star.predict(order, params(sigma=0.5)))
    moved = np.asarray(star.predict(order, params(sigma=0.5)._replace(stellar_velocity_kms=velocity)))
    # The dip is in wavelength space, so a positive velocity moves it redward.
    shift_nm = wavelength[np.argmin(moved)] - wavelength[np.argmin(at_rest)]
    expected_nm = wavelength[np.argmin(at_rest)] * velocity / 299792.458
    assert abs(shift_nm - expected_nm) < 2.0 * (wavelength[1] - wavelength[0])

    # A flat source leaves the telluric spectrum untouched by the same parameter.
    telluric, tnu = make_model()
    flat_order = SpectralOrder(wavelength, np.ones(200), np.full(200, 1e-3),
                               source_flux_model_grid=np.ones(tnu.size))
    still = np.asarray(telluric.predict(flat_order, params(sigma=0.5)))
    also = np.asarray(telluric.predict(flat_order, params(sigma=0.5)._replace(stellar_velocity_kms=velocity)))
    np.testing.assert_allclose(still, also, rtol=0.0, atol=1e-12)


def test_stellar_velocity_gradient_matches_central_difference():
    star, nu = flat_model()
    wavelength = np.linspace(1.0e7 / nu[-40], 1.0e7 / nu[40], 80)
    order = SpectralOrder(
        wavelength, np.ones(80), np.full(80, 1e-3),
        source_flux_model_grid=source_with_dip(nu, 4305.0),
    )

    def statistic(velocity):
        weights = jnp.linspace(0.5, 1.5, wavelength.size)
        return jnp.sum(weights * star.predict(order, params(sigma=0.8)._replace(stellar_velocity_kms=velocity)))

    point, step = 3.0, 1e-3
    automatic = float(jax.grad(statistic)(jnp.asarray(point)))
    finite = (float(statistic(point + step)) - float(statistic(point - step))) / (2.0 * step)
    np.testing.assert_allclose(automatic, finite, rtol=2e-5, atol=1e-9)


def test_stellar_velocity_gradient_is_continuous_across_sample_boundaries():
    """Linear interpolation would make this gradient a staircase."""
    star, nu = flat_model()
    wavelength = np.linspace(1.0e7 / nu[-40], 1.0e7 / nu[40], 80)
    order = SpectralOrder(
        wavelength, np.ones(80), np.full(80, 1e-3),
        source_flux_model_grid=source_with_dip(nu, 4305.0),
    )

    def statistic(velocity):
        weights = jnp.linspace(0.5, 1.5, wavelength.size)
        return jnp.sum(weights * star.predict(order, params(sigma=0.8)._replace(stellar_velocity_kms=velocity)))

    gradient = jax.jit(jax.grad(statistic))
    # Sweep across roughly three sample boundaries of the model grid.
    velocities = np.linspace(0.0, 3.0 * star.velocity_step_kms, 240)
    values = np.asarray([float(gradient(jnp.asarray(v))) for v in velocities])
    jumps = np.abs(np.diff(values))
    assert jumps.max() < 0.05 * (values.max() - values.min())


def test_point_sampling_returns_the_interpolated_value_itself():
    model, nu = make_model()
    wavelength = np.linspace(1.0e7 / nu[-30], 1.0e7 / nu[30], 60)
    order = SpectralOrder(wavelength, np.ones(60), np.full(60, 1e-3))
    point_model = TelluricModel(
        model.profile, np.asarray(model.wavenumber_cm1), model.opacity, pixel_integration="point"
    )
    parameters = params()

    wavelength_hi = 1.0e7 / np.asarray(model.wavenumber_cm1)
    raw_hi = np.asarray(model.transmission(parameters, order.zenith_angle_deg))
    convolved_hi = np.asarray(model._convolve_lsf(jnp.asarray(raw_hi), jnp.asarray(parameters.lsf_sigma_kms)))
    expected = np.interp(wavelength, wavelength_hi[::-1], convolved_hi[::-1])

    point = np.asarray(point_model.predict(order, parameters))
    np.testing.assert_allclose(point, expected, rtol=0.0, atol=1e-12)
    # Simpson averages the pixel edges in as well, so it must differ.
    simpson = np.asarray(model.predict(order, parameters))
    assert not np.allclose(simpson, point, atol=1e-10)


def test_pixel_integration_mode_is_validated():
    model, nu = make_model()
    with pytest.raises(ValueError, match="pixel_integration"):
        TelluricModel(model.profile, np.asarray(model.wavenumber_cm1), model.opacity,
                      pixel_integration="boxcar")


def test_boxcar_fts_profile_reports_its_measured_line_shape():
    profile = BoxcarFTSInstrumentProfile(mopd_cm=15.167, wavenumber_center_cm1=5012.0)
    np.testing.assert_allclose(profile.fwhm_cm1, 1.20671 / (2.0 * 15.167), rtol=1e-12)
    np.testing.assert_allclose(profile.resolving_power, 125990.0, rtol=1e-3)
    np.testing.assert_allclose(profile.first_zero_kms, 299792.458 / (2 * 15.167 * 5012.0), rtol=1e-12)


def test_boxcar_fts_profile_rings_where_a_gaussian_cannot():
    """An unapodized sinc undershoots beside a sharp edge; a Gaussian never does."""
    star, nu = flat_model()
    instrument = BoxcarFTSInstrumentProfile(
        mopd_cm=15.167, wavenumber_center_cm1=float(nu[nu.size // 2]), max_residual_sigma_kms=0.0
    )
    spectrum = jnp.asarray(np.where(np.arange(nu.size) < nu.size // 2, 1.0, 0.0))
    convolved = np.asarray(instrument.convolve(spectrum, params(), star.velocity_step_kms))
    interior = convolved[20:-20]
    assert interior.min() < -1e-3
    gaussian = np.asarray(star._convolve_lsf(spectrum, jnp.asarray(2.0)))
    assert gaussian[20:-20].min() >= -1e-12


def stellar_fit_setup():
    nu = np.geomspace(4300.0, 4310.0, 4096)
    profile = AtmosphereProfile(
        pressure_edges_bar=[0.1, 0.5, 1.0],
        temperature_k=[240.0, 280.0],
        altitude_km=[10.0, 2.0],
        vmr={"H2O": [2.0e-4, 5.0e-3]},
    )
    line = np.exp(-0.5 * ((nu - 4303.0) / 0.05) ** 2) * 2.0e-23
    model = TelluricModel(profile, nu, ArrayOpacityBackend({"H2O": np.vstack([line, 1.1 * line])}))
    source = np.ones_like(nu)
    for center in (4302.0, 4305.0, 4306.5, 4308.0):
        source = source * source_with_dip(nu, center, width_cm1=0.06, depth=0.4)
    wavelength = np.linspace(1.0e7 / nu[-60], 1.0e7 / nu[60], 300)
    return model, nu, wavelength, source


def test_fit_recovers_an_injected_stellar_velocity():
    model, nu, wavelength, source = stellar_fit_setup()
    truth = params(scale=0.1, sigma=3.0)._replace(stellar_velocity_kms=7.0)
    blank = SpectralOrder(
        wavelength, np.ones(300), np.full(300, 1e-3), source_flux_model_grid=source
    )
    flux = np.asarray(model.predict(blank, truth))
    order = SpectralOrder(
        wavelength, flux, np.full(300, 1e-3), source_flux_model_grid=source
    )
    fixed = 1.0e-12
    bounds = {
        "H2O": (0.1 - fixed, 0.1 + fixed),
        "velocity_kms": (-fixed, fixed),
        "stellar_velocity_kms": (-20.0, 20.0),
        "wavelength_stretch": (-fixed, fixed),
        "lsf_sigma_kms": (3.0 - fixed, 3.0 + fixed),
        "continuum_0": (-fixed, fixed),
        "continuum_1": (-fixed, fixed),
        "continuum_2": (-fixed, fixed),
        "log_jitter": (np.log(1.0e-4) - fixed, np.log(1.0e-4) + fixed),
    }
    initial = params(scale=0.1, sigma=3.0)._replace(stellar_velocity_kms=0.0)

    result = fit_order(model, order, initial, bounds)

    assert result.success, result.message
    assert abs(float(result.parameters.stellar_velocity_kms) - 7.0) < 0.05
    assert result.covariance.shape == (9, 9)


def test_fit_requires_stellar_velocity_bounds_for_a_model_grid_source():
    model, nu, wavelength, source = stellar_fit_setup()
    order = SpectralOrder(
        wavelength, np.ones(300), np.full(300, 1e-3), source_flux_model_grid=source
    )
    bounds = {
        "H2O": (-1.0, 1.0),
        "velocity_kms": (-3.0, 3.0),
        "wavelength_stretch": (0.0, 0.0),
        "lsf_sigma_kms": (1.0, 5.0),
        "continuum_0": (-0.1, 0.1),
        "continuum_1": (0.0, 0.0),
        "continuum_2": (0.0, 0.0),
        "log_jitter": (np.log(1.0e-5), np.log(1.0e-5)),
    }
    with pytest.raises(ValueError, match="stellar_velocity_kms"):
        fit_order(model, order, params(), bounds)


def test_stellar_broadening_widens_the_star_and_not_the_atmosphere():
    star, nu = flat_model()
    wavelength = np.linspace(1.0e7 / nu[-40], 1.0e7 / nu[40], 200)
    order = SpectralOrder(
        wavelength, np.ones(200), np.full(200, 1e-3),
        source_flux_model_grid=source_with_dip(nu, 4305.0),
    )
    sharp = np.asarray(star.predict(order, params(sigma=0.5)))
    wide = np.asarray(star.predict(order, params(sigma=0.5)._replace(stellar_broadening_kms=3.0)))
    # Broadening keeps the dip's area and lowers its depth.
    assert 1.0 - wide.min() < 0.9 * (1.0 - sharp.min())
    np.testing.assert_allclose(np.sum(1.0 - wide), np.sum(1.0 - sharp), rtol=1e-2)

    # A flat source: the telluric lines see only lsf_sigma_kms.
    telluric, tnu = make_model()
    flat_order = SpectralOrder(wavelength, np.ones(200), np.full(200, 1e-3),
                               source_flux_model_grid=np.ones(tnu.size))
    still = np.asarray(telluric.predict(flat_order, params(sigma=0.5)))
    also = np.asarray(telluric.predict(flat_order, params(sigma=0.5)._replace(stellar_broadening_kms=3.0)))
    np.testing.assert_allclose(still, also, rtol=0.0, atol=1e-12)


def test_stellar_broadening_is_opt_in_and_keeps_the_vector_layout():
    model, nu, wavelength, source = stellar_fit_setup()
    order = SpectralOrder(wavelength, np.ones(300), np.full(300, 1e-3), source_flux_model_grid=source)
    plain = OrderObjective(model, order, 3)
    assert "stellar_broadening_kms" not in plain.codec.names
    freed = OrderObjective(model, order, 3, stellar_broadening=True)
    assert freed.codec.names == (*plain.codec.names[:3], "stellar_broadening_kms", *plain.codec.names[3:])
    no_source = SpectralOrder(wavelength, np.ones(300), np.full(300, 1e-3), source_flux=np.ones(300))
    with pytest.raises(ValueError, match="model-grid source"):
        OrderObjective(model, no_source, 3, stellar_broadening=True)


def test_fit_recovers_an_injected_stellar_broadening():
    model, nu, wavelength, source = stellar_fit_setup()
    truth = params(scale=0.1, sigma=1.0)._replace(stellar_broadening_kms=4.0)
    blank = SpectralOrder(wavelength, np.ones(300), np.full(300, 1e-3), source_flux_model_grid=source)
    flux = np.asarray(model.predict(blank, truth))
    order = SpectralOrder(wavelength, flux, np.full(300, 1e-3), source_flux_model_grid=source)
    fixed = 1.0e-12
    bounds = {
        "H2O": (0.1 - fixed, 0.1 + fixed),
        "velocity_kms": (-fixed, fixed),
        "stellar_velocity_kms": (-fixed, fixed),
        "stellar_broadening_kms": (0.05, 10.0),
        "wavelength_stretch": (-fixed, fixed),
        "lsf_sigma_kms": (0.05, 10.0),
        "continuum_0": (-fixed, fixed),
        "continuum_1": (-fixed, fixed),
        "continuum_2": (-fixed, fixed),
        "log_jitter": (np.log(1.0e-4) - fixed, np.log(1.0e-4) + fixed),
    }
    initial = params(scale=0.1, sigma=2.0)._replace(stellar_broadening_kms=2.0)

    result = fit_order(model, order, initial, bounds)

    # The telluric line pins the instrument; the rest of the solar width is the star's.
    assert result.success, result.message
    assert abs(float(result.parameters.lsf_sigma_kms) - 1.0) < 0.05
    assert abs(float(result.parameters.stellar_broadening_kms) - 4.0) < 0.1


class SelfBroadenedBackend:
    """Toy opacity whose line width responds to the self-broadening pressure.

    ``ArrayOpacityBackend`` ignores partial pressure, so it cannot exercise the
    one route a fitted column scale takes into a real opacity kernel. This one
    does, while staying cheap enough for a unit test.
    """

    species = ("H2O",)

    def __init__(self, wavenumber_cm1, center=4305.0, strength=2.0e-23, sensitivity=60.0):
        self.wavenumber_cm1 = np.asarray(wavenumber_cm1, dtype=float)
        self.center = center
        self.strength = strength
        self.sensitivity = sensitivity

    def cross_sections(self, temperature_k, pressure_bar, partial_pressure_bar):
        fraction = jnp.asarray(partial_pressure_bar["H2O"]) / jnp.asarray(pressure_bar)
        width = 0.035 * (1.0 + self.sensitivity * fraction)
        offset = jnp.asarray(self.wavenumber_cm1)[None, :] - self.center
        return {"H2O": self.strength * jnp.exp(-0.5 * (offset / width[:, None]) ** 2)}


def make_self_broadened_model():
    nu = np.geomspace(4300.0, 4310.0, 512)
    profile = AtmosphereProfile(
        pressure_edges_bar=[0.1, 0.5, 1.0],
        temperature_k=[240.0, 280.0],
        altitude_km=[10.0, 2.0],
        vmr={"H2O": [2.0e-4, 5.0e-3]},
    )
    return TelluricModel(profile, nu, SelfBroadenedBackend(nu)), nu


def test_precomputed_opacity_is_exact_at_its_own_reference():
    model, _ = make_self_broadened_model()
    for mode in ("linear", "frozen"):
        precomputed = model.precompute_opacity(params(scale=0.25), self_broadening=mode)
        exact = np.asarray(model.transmission(params(scale=0.25)))
        actual = np.asarray(precomputed.transmission(params(scale=0.25)))
        np.testing.assert_allclose(actual, exact, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(
    "sensitivity,tolerance,ratio", [(4.0, 5.0e-4, 0.05), (60.0, 5.0e-2, 0.25)]
)
def test_linear_self_broadening_beats_freezing_away_from_the_reference(
    sensitivity, tolerance, ratio
):
    """The first-order term is why a fit using this needs no outer iteration.

    ``gamma_self / gamma_air`` is about five for water, so a real line width
    grows roughly like ``1 + 4 * vmr``. The second case is a stress test
    fifteen times beyond that, where a first-order expansion is expected to
    degrade -- it still beats freezing fourfold, but it no longer hides under
    the noise, which is the boundary of the approximation's usefulness.
    """
    model, nu = make_self_broadened_model()
    model.opacity = SelfBroadenedBackend(nu, sensitivity=sensitivity)
    linear = model.precompute_opacity(self_broadening="linear")
    frozen = model.precompute_opacity(self_broadening="frozen")
    for scale in (-0.7, -0.3, 0.3, 0.7):
        exact = np.asarray(model.transmission(params(scale=scale)))
        linear_error = np.max(np.abs(np.asarray(linear.transmission(params(scale=scale))) - exact))
        frozen_error = np.max(np.abs(np.asarray(frozen.transmission(params(scale=scale))) - exact))
        assert linear_error < ratio * frozen_error
        assert linear_error < tolerance


def test_precomputed_opacity_keeps_the_column_scale_differentiable():
    model, _ = make_self_broadened_model()
    precomputed = model.precompute_opacity()

    def total(scale):
        return jnp.sum(precomputed.transmission(params(scale=scale)))

    step = 1.0e-5
    expected = (float(total(0.2 + step)) - float(total(0.2 - step))) / (2.0 * step)
    np.testing.assert_allclose(float(jax.grad(total)(0.2)), expected, rtol=1e-6)


def test_precomputed_opacity_leaves_the_rest_of_the_model_alone():
    model, nu = make_self_broadened_model()
    precomputed = model.precompute_opacity()
    assert precomputed.continuum is model.continuum
    assert precomputed.accuracy_mode == model.accuracy_mode
    assert precomputed.species == model.species
    assert precomputed.velocity_step_kms == model.velocity_step_kms
    assert model.opacity is not precomputed.opacity


@pytest.mark.parametrize(
    "kwargs", [{"self_broadening": "quadratic"}, {"relative_step": 0.0}, {"relative_step": 1.5}]
)
def test_precompute_opacity_validates_its_arguments(kwargs):
    model, _ = make_self_broadened_model()
    with pytest.raises(ValueError):
        model.precompute_opacity(**kwargs)


def test_linearized_backend_rejects_inconsistent_arrays():
    values = {"H2O": np.ones((2, 8))}
    with pytest.raises(ValueError):
        LinearizedOpacityBackend(values, {"H2O": np.ones((2, 8))}, {"H2O": np.ones(3)})
    with pytest.raises(ValueError):
        LinearizedOpacityBackend(values, {"CO2": np.ones((2, 8))}, {"H2O": np.ones(2)})
    with pytest.raises(ValueError):
        LinearizedOpacityBackend(values, {"H2O": np.full((2, 8), np.nan)}, {"H2O": np.ones(2)})


def test_linearized_backend_cannot_return_a_negative_cross_section():
    backend = LinearizedOpacityBackend(
        {"H2O": np.ones((1, 4))}, {"H2O": np.full((1, 4), -10.0)}, {"H2O": np.zeros(1)}
    )
    actual = backend.cross_sections(jnp.ones(1), jnp.ones(1), {"H2O": jnp.array([1.0])})
    assert np.all(np.asarray(actual["H2O"]) == 0.0)


def test_shared_objective_matches_a_fit_that_compiles_per_call():
    """One compilation must serve every stage of a staged fit."""
    model, nu = make_model()
    wavelength = np.linspace(1.0e7 / nu[-20], 1.0e7 / nu[20], 120)
    blank = SpectralOrder(wavelength, np.ones(120), np.full(120, 2.0e-3))
    flux = np.asarray(model.predict(blank, params(scale=0.3)))
    order = SpectralOrder(wavelength, flux, np.full(120, 2.0e-3))
    stages = [
        {"H2O": (0.0, 0.0), "velocity_kms": (-2.0, 2.0)},
        {"H2O": (-1.0, 1.0), "velocity_kms": (0.0, 0.0)},
    ]
    common = {
        "wavelength_stretch": (0.0, 0.0), "lsf_sigma_kms": (2.8, 2.8),
        "continuum_0": (-0.2, 0.2), "continuum_1": (0.0, 0.0), "continuum_2": (0.0, 0.0),
        "log_jitter": (np.log(1.0e-4), np.log(1.0e-4)),
    }
    shared = OrderObjective(model, order, 3)
    current_shared = current_plain = params(scale=0.0)
    for stage in stages:
        bounds = {**common, **stage}
        current_shared = fit_order(model, order, current_shared, bounds, objective=shared).parameters
        current_plain = fit_order(model, order, current_plain, bounds).parameters
    np.testing.assert_allclose(
        float(current_shared.log_column_scales["H2O"]),
        float(current_plain.log_column_scales["H2O"]), rtol=1e-10, atol=1e-12,
    )
    np.testing.assert_allclose(
        float(current_shared.velocity_kms), float(current_plain.velocity_kms),
        rtol=1e-10, atol=1e-12,
    )


def test_shared_objective_rejects_a_different_model_or_order():
    model, nu = make_model()
    other, _ = make_model()
    wavelength = np.linspace(1.0e7 / nu[-20], 1.0e7 / nu[20], 60)
    order = SpectralOrder(wavelength, np.ones(60), np.full(60, 1.0e-3))
    bounds = {
        "H2O": (-1.0, 1.0), "velocity_kms": (0.0, 0.0), "wavelength_stretch": (0.0, 0.0),
        "lsf_sigma_kms": (2.8, 2.8), "continuum_0": (0.0, 0.0), "continuum_1": (0.0, 0.0),
        "continuum_2": (0.0, 0.0), "log_jitter": (np.log(1.0e-4), np.log(1.0e-4)),
    }
    shared = OrderObjective(model, order, 3)
    with pytest.raises(ValueError, match="different model or order"):
        fit_order(other, order, params(), bounds, objective=shared)
    with pytest.raises(ValueError, match="different continuum degree"):
        initial = TelluricParameters(
            {"H2O": 0.0}, 0.0, 0.0, 2.8, jnp.array([0.0, 0.0]), np.log(1.0e-4)
        )
        fit_order(model, order, initial, {**bounds}, objective=shared)


def test_trimming_keeps_the_original_samples_and_covers_the_window():
    """Trimming must not move the samples, or it changes what is modelled."""
    full = constant_velocity_grid(2200.0, 2220.0, resolving_power=100_000.0,
                                  samples_per_resolution=4.0, margin_cm1=25.0)
    nu_min, nu_max = 1.0e7 / 2220.0, 1.0e7 / 2200.0
    trimmed = trim_wavenumber_grid(full, nu_min, nu_max, 2.0)
    assert trimmed.size < full.size
    assert np.all(np.isin(trimmed, full))
    # Same spacing and the same phase: a contiguous run of the original.
    start = int(np.flatnonzero(full == trimmed[0])[0])
    np.testing.assert_array_equal(trimmed, full[start : start + trimmed.size])
    assert trimmed[0] <= nu_min and trimmed[-1] >= nu_max
    # The bracketing sample may sit one step beyond the requested margin.
    step = trimmed[1] - trimmed[0]
    assert trimmed[0] >= nu_min - 2.0 - 2.0 * step
    assert trimmed[-1] <= nu_max + 2.0 + 2.0 * step


def test_trimming_refuses_to_lose_the_window_or_the_grid():
    full = constant_velocity_grid(2200.0, 2220.0, margin_cm1=25.0)
    nu_min, nu_max = 1.0e7 / 2220.0, 1.0e7 / 2200.0
    with pytest.raises(ValueError, match="does not cover"):
        trim_wavenumber_grid(full[: full.size // 2], nu_min, nu_max, 5.0)
    with pytest.raises(ValueError, match="too few samples"):
        narrow = np.geomspace(4500.0, 4500.01, 10)
        trim_wavenumber_grid(narrow, 4500.004, 4500.005, 0.0)
    with pytest.raises(ValueError, match="invalid window or margin"):
        trim_wavenumber_grid(full, nu_max, nu_min, 5.0)
    with pytest.raises(ValueError, match="increasing"):
        trim_wavenumber_grid(full[::-1], nu_min, nu_max, 5.0)


def test_a_trimmed_grid_predicts_what_the_untrimmed_one_did():
    """Only the line-wing margin is dropped, not anything the model reaches."""
    full = constant_velocity_grid(2200.0, 2220.0, resolving_power=100_000.0,
                                  samples_per_resolution=4.0, margin_cm1=25.0)
    nu_min, nu_max = 1.0e7 / 2220.0, 1.0e7 / 2200.0
    profile = AtmosphereProfile(
        pressure_edges_bar=[0.1, 0.5, 1.0], temperature_k=[240.0, 280.0],
        altitude_km=[10.0, 2.0], vmr={"H2O": [2.0e-4, 5.0e-3]},
    )
    wavelength = np.linspace(2201.0, 2219.0, 200)
    flux = np.ones(200)
    predictions = {}
    for margin in (25.0, 3.0):
        grid = trim_wavenumber_grid(full, nu_min, nu_max, margin)
        # The same lines on both grids; only where they are evaluated changes.
        line = np.exp(-0.5 * ((grid - 4530.0) / 0.02) ** 2) * 3.0e-22
        model = TelluricModel(profile, grid, ArrayOpacityBackend(
            {"H2O": np.vstack([line, 1.2 * line])}))
        order = SpectralOrder(wavelength, flux, np.full(200, 0.005))
        predictions[margin] = np.asarray(model.predict(order, params(sigma=2.0)))
    difference = np.abs(predictions[25.0] - predictions[3.0])
    assert difference.max() < 1.0e-6, difference.max()


def _covariance_fixture(count=200, noise=2.0e-3, seed=0):
    """A well-conditioned fit on data with exactly the assumed white noise."""
    model, nu = make_model()
    wavelength = np.linspace(1.0e7 / nu[-20], 1.0e7 / nu[20], count)
    blank = SpectralOrder(wavelength, np.ones(count), np.full(count, noise))
    truth = params(scale=0.3)
    clean = np.asarray(model.predict(blank, truth))
    flux = clean + np.random.default_rng(seed).normal(0.0, noise, count)
    order = SpectralOrder(wavelength, flux, np.full(count, noise))
    bounds = {
        "H2O": (-1.0, 1.0), "velocity_kms": (0.0, 0.0), "wavelength_stretch": (0.0, 0.0),
        "lsf_sigma_kms": (2.8, 2.8), "continuum_0": (-0.3, 0.3),
        "continuum_1": (0.0, 0.0), "continuum_2": (0.0, 0.0),
        "log_jitter": (np.log(1.0e-8), np.log(1.0e-8)),
    }
    return model, order, bounds, truth


def test_covariance_inverts_the_objective_hessian():
    """It must be the curvature of the objective, not the optimizer's guess."""
    model, order, bounds, _ = _covariance_fixture()
    result = fit_order(model, order, params(scale=0.0), bounds)
    assert result.covariance is not None, result.message
    objective = OrderObjective(model, order, 3)
    vector = objective.codec.pack(result.parameters)
    free = [objective.codec.names.index(n) for n in ("H2O", "continuum_0")]

    step = 1.0e-5
    numerical = np.zeros((2, 2))
    for a in range(2):
        for b in range(2):
            shifted = np.zeros(4)
            total = 0.0
            for sa, sb, sign in ((1, 1, 1.0), (1, -1, -1.0), (-1, 1, -1.0), (-1, -1, 1.0)):
                probe = vector.copy()
                probe[free[a]] += sa * step
                probe[free[b]] += sb * step
                total += sign * objective(probe)[0]
            numerical[a, b] = total / (4.0 * step * step)
            del shifted
    analytic = np.linalg.inv(result.covariance[np.ix_(free, free)])
    np.testing.assert_allclose(analytic, numerical, rtol=2e-3)


def test_formal_errors_match_the_scatter_when_the_noise_model_is_true():
    """The whole point: with genuinely white noise the formal sigma is right.

    On real data the residual is dominated by correlated model error and the
    same number comes out several times too small -- which is why FitResult
    documents it as formal rather than as an uncertainty.
    """
    recovered, reported = [], []
    for seed in range(8):
        model, order, bounds, _ = _covariance_fixture(seed=seed)
        result = fit_order(model, order, params(scale=0.0), bounds)
        assert result.covariance is not None, result.message
        index = list(_ParameterCodec(model.species, 3).names).index("H2O")
        recovered.append(float(result.parameters.log_column_scales["H2O"]))
        reported.append(np.sqrt(result.covariance[index, index]))

    scatter = float(np.std(recovered, ddof=1))
    formal = float(np.mean(reported))
    assert 0.55 < scatter / formal < 1.8, f"scatter {scatter:.3e} against formal {formal:.3e}"


def test_a_parameter_resting_on_a_bound_is_named_and_excluded():
    model, order, bounds, _ = _covariance_fixture()
    # A ceiling far below the solution, so the fit must stop against it.
    bounds = {**bounds, "H2O": (-1.0, 0.05)}
    result = fit_order(model, order, params(scale=0.0), bounds)
    assert "H2O" in result.at_bound
    index = list(_ParameterCodec(model.species, 3).names).index("H2O")
    if result.covariance is not None:
        assert result.covariance[index, index] == 0.0


def test_correlation_is_unit_diagonal_and_symmetric_where_it_is_defined():
    model, order, bounds, _ = _covariance_fixture()
    result = fit_order(model, order, params(scale=0.0), bounds)
    assert result.correlation is not None
    free = [list(_ParameterCodec(model.species, 3).names).index(n)
            for n in ("H2O", "continuum_0")]
    block = result.correlation[np.ix_(free, free)]
    np.testing.assert_allclose(np.diag(block), 1.0, rtol=1e-10)
    np.testing.assert_allclose(block, block.T, rtol=1e-10)
    assert np.all(np.abs(block) <= 1.0 + 1e-10)
    assert result.condition_number is not None and result.condition_number > 1.0


def test_skipping_the_covariance_changes_nothing_but_the_covariance():
    """Only this call ever compiles the Hessian, and that compile is 8.2 s."""
    model, order, bounds, _ = _covariance_fixture()
    full = fit_order(model, order, params(scale=0.0), bounds)
    cheap = fit_order(model, order, params(scale=0.0), bounds, covariance=False)

    assert cheap.covariance is None and cheap.correlation is None
    assert cheap.condition_number is None and cheap.at_bound == ()
    assert full.covariance is not None
    assert cheap.objective == pytest.approx(full.objective, rel=1e-12)
    np.testing.assert_allclose(
        np.asarray(cheap.parameters.continuum_coeffs),
        np.asarray(full.parameters.continuum_coeffs), rtol=1e-12)
    assert float(cheap.parameters.log_column_scales["H2O"]) == pytest.approx(
        float(full.parameters.log_column_scales["H2O"]), rel=1e-12)


def test_rebinding_an_objective_serves_another_observation():
    """One compilation per echelle order, not per order per frame.

    The saving is the whole XLA compilation, which on an IGRINS order is most
    of what the fit costs. It is only sound if the rebound objective gives the
    same answer as a freshly built one, so that is what this checks.
    """
    model, first, bounds, _ = _covariance_fixture(seed=0)
    # A second frame: the same grid and source, different noise and a
    # different slant path, which is exactly what changes between frames.
    _, other, _, _ = _covariance_fixture(seed=7)
    second = SpectralOrder(other.wavelength_vacuum_nm, other.flux, other.uncertainty,
                           zenith_angle_deg=35.0)

    shared = OrderObjective(model, first, 3)
    fit_order(model, first, params(scale=0.0), bounds, objective=shared)
    rebound = fit_order(model, second, params(scale=0.0), bounds,
                        objective=shared.rebind(second))
    fresh = fit_order(model, second, params(scale=0.0), bounds)

    assert shared.order is second
    assert float(rebound.parameters.log_column_scales["H2O"]) == pytest.approx(
        float(fresh.parameters.log_column_scales["H2O"]), abs=1e-6)
    assert rebound.objective == pytest.approx(fresh.objective, rel=1e-6)
    np.testing.assert_allclose(rebound.model_flux, fresh.model_flux, atol=1e-8)


def test_rebinding_refuses_a_different_grid():
    """The compiled graph is only valid for the wavelengths it was built on."""
    model, first, _, _ = _covariance_fixture()
    shared = OrderObjective(model, first, 3)
    shifted = SpectralOrder(np.asarray(first.wavelength_vacuum_nm) + 0.01,
                            first.flux, first.uncertainty)
    with pytest.raises(ValueError, match="identical wavelength grid"):
        shared.rebind(shifted)
    assert shared.order is first, "a refused rebind must leave the objective alone"


def test_the_zenith_angle_can_be_overridden_for_tracing():
    """SpectralOrder validates its angle eagerly, so a traced one cannot live there."""
    model, order, _, truth = _covariance_fixture()
    steep = SpectralOrder(order.wavelength_vacuum_nm, order.flux, order.uncertainty,
                          zenith_angle_deg=60.0)
    np.testing.assert_allclose(
        np.asarray(model.predict(order, truth, zenith_angle_deg=60.0)),
        np.asarray(model.predict(steep, truth)), rtol=1e-12)
    # And the default still comes from the order itself.
    np.testing.assert_allclose(
        np.asarray(model.predict(order, truth)),
        np.asarray(model.predict(order, truth, zenith_angle_deg=order.zenith_angle_deg)),
        rtol=1e-12)


# Per-species transmission. The review page shows each absorber's own
# contribution, and a decomposition that did not multiply back to the fitted
# transmission would be fiction presented as evidence.

def _two_species_model():
    # constant_velocity_grid takes WAVELENGTHS in nm and returns wavenumbers.
    # Getting that backwards puts the lines off the grid, transmission at 1.0
    # everywhere, and every identity below holds trivially.
    nu = constant_velocity_grid(2320.0, 2325.0, resolving_power=60000.0,
                                samples_per_resolution=3.0, margin_cm1=1.0)
    assert 4300.0 < nu[0] < nu[-1] < 4320.0
    profile = AtmosphereProfile(
        pressure_edges_bar=[0.01, 0.3, 1.0],
        temperature_k=[240.0, 280.0],
        altitude_km=[10.0, 2.0],
        vmr={"H2O": [2.0e-4, 5.0e-3], "CO2": [4.0e-4, 4.0e-4]},
    )
    water = np.exp(-0.5 * ((nu - 4308.0) / 0.03) ** 2) * 3.0e-22
    carbon = np.exp(-0.5 * ((nu - 4304.0) / 0.05) ** 2) * 8.0e-22
    opacity = ArrayOpacityBackend({"H2O": np.vstack([water, 1.3 * water]),
                                   "CO2": np.vstack([carbon, 0.7 * carbon])})
    return TelluricModel(profile, nu, opacity), nu


def _two_species_params(**scales):
    return TelluricParameters(
        log_column_scales={"H2O": 0.0, "CO2": 0.0, **scales},
        velocity_kms=0.0, wavelength_stretch=0.0, lsf_sigma_kms=2.8,
        continuum_coeffs=jnp.array([0.0, 0.0, 0.0]), log_jitter=np.log(1.0e-4),
    )


def test_species_transmission_multiplies_back_to_the_total():
    model, _ = _two_species_model()
    parameters = _two_species_params(H2O=0.4, CO2=-0.3)

    pieces = model.species_transmission(parameters, zenith_angle_deg=55.0)
    assert set(pieces) == {"H2O", "CO2"}
    # Both must actually absorb, or the product identity is vacuous.
    for species, values in pieces.items():
        assert np.min(np.asarray(values)) < 0.7, f"{species} barely absorbs here"

    product = np.ones_like(np.asarray(pieces["H2O"]))
    for values in pieces.values():
        product = product * np.asarray(values)
    total = np.asarray(model.transmission(parameters, zenith_angle_deg=55.0))
    np.testing.assert_allclose(product, total, rtol=1e-12, atol=1e-12)


def test_species_transmission_isolates_one_absorber():
    """Zeroing the others must reproduce that species' own curve, or the page
    would be attributing one molecule's lines to another."""
    model, _ = _two_species_model()
    parameters = _two_species_params(H2O=0.4, CO2=-0.3)

    water = np.asarray(model.species_transmission(parameters)["H2O"])
    alone = np.asarray(model.transmission(
        parameters._replace(log_column_scales={"H2O": 0.4, "CO2": -80.0})))
    np.testing.assert_allclose(water, alone, rtol=1e-10, atol=1e-10)


def test_species_transmission_keeps_the_continuum_out_of_the_water_line():
    """The MT_CKD continuum is not a line species and is a standing suspect in
    this package's residuals, so it gets its own trace rather than hiding
    inside H2O's."""
    model, nu = _two_species_model()
    coefficient_nu = np.arange(4280.0, 4340.0, 5.0)
    continuum = MTCKDWaterContinuum(
        nu, coefficient_nu,
        np.full_like(coefficient_nu, 2.0e-28), np.full_like(coefficient_nu, 3.0e-28),
        np.full_like(coefficient_nu, 4.2))
    with_continuum = TelluricModel(
        model.profile, nu, model.opacity, continuum=continuum, accuracy_mode="mt_ckd")
    parameters = _two_species_params(H2O=0.4, CO2=-0.3)

    pieces = with_continuum.species_transmission(parameters)
    assert set(pieces) == {"H2O", "CO2", "continuum"}
    assert np.all(np.asarray(pieces["continuum"]) < 1.0)
    # H2O's own trace is unchanged by the continuum's presence.
    np.testing.assert_allclose(
        np.asarray(pieces["H2O"]),
        np.asarray(model.species_transmission(parameters)["H2O"]), rtol=1e-12)

    product = np.ones_like(np.asarray(pieces["H2O"]))
    for values in pieces.values():
        product = product * np.asarray(values)
    np.testing.assert_allclose(
        product, np.asarray(with_continuum.transmission(parameters)),
        rtol=1e-12, atol=1e-12)


class DippingBackend(SelfBroadenedBackend):
    """The toy line plus a negative lobe beside it, as line coupling makes."""

    def cross_sections(self, temperature_k, pressure_bar, partial_pressure_bar):
        line = super().cross_sections(temperature_k, pressure_bar, partial_pressure_bar)["H2O"]
        offset = jnp.asarray(self.wavenumber_cm1)[None, :] - (self.center + 2.0)
        return {"H2O": line - 0.01 * self.strength * jnp.exp(-0.5 * (offset / 0.1) ** 2)}


def test_model_clips_negative_cross_sections_wherever_they_are_used():
    model, nu = make_self_broadened_model()
    model.opacity = DippingBackend(nu)
    transmission = np.asarray(model.transmission(params()))
    pieces = model.species_transmission(params())
    assert transmission.max() <= 1.0
    np.testing.assert_array_equal(np.asarray(pieces["H2O"]) <= 1.0, True)
    # Exactly the model of the same cross sections with the negatives removed.
    clipped, _ = make_self_broadened_model()
    raw = DippingBackend(nu)
    clipped.opacity = type("Clipped", (), {
        "species": ("H2O",),
        "cross_sections": lambda self, t, p, pp: {
            "H2O": jnp.maximum(raw.cross_sections(t, p, pp)["H2O"], 0.0)}})()
    np.testing.assert_array_equal(transmission, np.asarray(clipped.transmission(params())))


def test_precompute_refuses_or_clips_negative_optical_depth():
    model, nu = make_self_broadened_model()
    model.opacity = DippingBackend(nu)
    with pytest.raises(NegativeOpacityError) as refused:
        model.precompute_opacity()
    assert refused.value.species == "H2O" and refused.value.minimum < 0.0
    # Within the tolerance it is clipped, and agrees with the live model there.
    precomputed = model.precompute_opacity(negative_tolerance=-2.0 * refused.value.minimum)
    np.testing.assert_allclose(np.asarray(precomputed.transmission(params())),
                               np.asarray(model.transmission(params())), rtol=1e-12, atol=1e-14)
    with pytest.raises(ValueError):
        model.precompute_opacity(negative_tolerance=-1.0)


def lower_column_models():
    """A model with an H2O lower column, and the profile it should equal at a given split."""

    model, nu = make_model()
    shape = (2, len(nu))
    continuum = ReferenceWaterContinuum(
        reference_vmr=model.profile.vmr["H2O"],
        self_optical_depth=np.full(shape, 0.01),
        foreign_optical_depth=np.full(shape, 0.02),
    )
    split = TelluricModel(model.profile, nu, model.opacity, continuum=continuum,
                          lower_columns={"h2o": 1.0})
    return model, split, continuum, nu


def lower_params(whole, lower):
    return params(whole)._replace(log_column_scales={"H2O": whole, "H2O_LOW": lower})


def test_lower_column_scales_only_the_lowest_layers():
    model, split, continuum, nu = lower_column_models()
    assert split.column_parameters == ("H2O", "H2O_LOW")
    np.testing.assert_array_equal(split.lower_layers["H2O"], [False, True])
    vmr = np.asarray(model.profile.vmr["H2O"]) * np.exp(0.2) * np.array([1.0, np.exp(-0.7)])
    by_hand = TelluricModel(
        AtmosphereProfile(model.profile.pressure_edges_bar, model.profile.temperature_k,
                          model.profile.altitude_km, {"H2O": vmr}),
        nu, model.opacity, continuum=continuum)
    np.testing.assert_allclose(
        np.asarray(split.transmission(lower_params(0.2, -0.7), 30.0)),
        np.asarray(by_hand.transmission(params(0.0), 30.0)), rtol=1e-13)
    # Without the key, or with it at zero, nothing changes.
    np.testing.assert_array_equal(np.asarray(split.transmission(params(0.2))),
                                  np.asarray(split.transmission(lower_params(0.2, 0.0))))


def test_lower_column_is_a_free_parameter_of_the_objective():
    _, split, _, nu = lower_column_models()
    wavelength = 1.0e7 / nu[::-1][50:-50]
    truth = lower_params(0.1, -0.5)
    blank = SpectralOrder(wavelength, np.ones(wavelength.size), np.full(wavelength.size, 1.0e-3))
    flux = np.asarray(split.predict(blank, truth))
    order = SpectralOrder(wavelength, flux, blank.uncertainty)
    objective = OrderObjective(split, order, 3)
    assert objective.codec.names[:2] == ("H2O", "H2O_LOW")
    _, gradient = objective(objective.codec.pack(lower_params(0.1, 0.0)))
    # Too much water low down: lowering H2O_LOW lowers the objective.
    assert gradient[1] > 0.0
    # The precomputed opacity carries the split too.
    precomputed = split.precompute_opacity(truth)
    np.testing.assert_allclose(np.asarray(precomputed.transmission(truth)),
                               np.asarray(split.transmission(truth)), rtol=1e-12)


def test_lower_column_needs_a_profile_species_and_a_positive_depth():
    model, nu = make_model()
    with pytest.raises(ValueError, match="no VMR profile"):
        TelluricModel(model.profile, nu, model.opacity, lower_columns={"CO2": 1.0})
    with pytest.raises(ValueError, match="positive"):
        TelluricModel(model.profile, nu, model.opacity, lower_columns={"H2O": 0.0})


def test_log_continuum_start_recovers_an_injected_continuum():
    from tellurix import log_continuum_start

    model, nu = make_model()
    wavelength = np.linspace(1.0e7 / nu[-20], 1.0e7 / nu[20], 120)
    truth = params(scale=0.3)._replace(continuum_coeffs=jnp.array([0.4, -0.2, 0.05]))
    blank = SpectralOrder(wavelength, np.ones(120), np.full(120, 1e-3))
    flux = np.asarray(model.predict(blank, truth))
    order = SpectralOrder(wavelength, flux, np.full(120, 1e-3))
    objective = OrderObjective(model, order, 3)
    # Noise-free, so the fit is exact where the model is not saturated.
    start = log_continuum_start(objective, truth._replace(continuum_coeffs=np.zeros(3)))
    np.testing.assert_allclose(start.continuum_coeffs, truth.continuum_coeffs, atol=1e-10)
    # Everything except the continuum is passed through untouched.
    assert start.log_column_scales == truth.log_column_scales
    assert start.lsf_sigma_kms == truth.lsf_sigma_kms


def test_log_continuum_start_leaves_parameters_when_too_few_pixels():
    from tellurix import log_continuum_start

    model, nu = make_model()
    wavelength = np.linspace(1.0e7 / nu[-20], 1.0e7 / nu[20], 120)
    mask = np.zeros(120, dtype=bool)
    mask[:5] = True
    order = SpectralOrder(wavelength, np.ones(120), np.full(120, 1e-3), mask=mask)
    objective = OrderObjective(model, order, 3)
    initial = params()._replace(continuum_coeffs=np.array([0.1, 0.0, 0.0]))
    assert log_continuum_start(objective, initial) is initial


def test_bounded_log_continuum_start_stays_in_the_box_and_beats_clipping():
    from tellurix import log_continuum_start

    model, nu = make_model()
    wavelength = np.linspace(1.0e7 / nu[-20], 1.0e7 / nu[20], 120)
    truth = params(scale=0.3)._replace(continuum_coeffs=jnp.array([0.4, -0.9, 0.3]))
    blank = SpectralOrder(wavelength, np.ones(120), np.full(120, 1e-3))
    order = SpectralOrder(wavelength, np.asarray(model.predict(blank, truth)), np.full(120, 1e-3))
    objective = OrderObjective(model, order, 3)
    box = [(-2.0, 2.0), (-0.5, 0.5), (-0.5, 0.5)]
    start = log_continuum_start(objective, truth._replace(continuum_coeffs=np.zeros(3)), bounds=box)
    lower, upper = np.asarray(box).T
    assert np.all(start.continuum_coeffs >= lower) and np.all(start.continuum_coeffs <= upper)
    clipped = truth._replace(continuum_coeffs=np.clip(np.asarray(truth.continuum_coeffs), lower, upper))
    assert objective(objective.codec.pack(start))[0] < objective(objective.codec.pack(clipped))[0]
    with pytest.raises(ValueError, match="one \\(lower, upper\\) pair"):
        log_continuum_start(objective, truth, bounds=box[:2])


def _jitter_free_fixture():
    model, nu = make_model()
    wavelength = np.linspace(1.0e7 / nu[-20], 1.0e7 / nu[20], 160)
    blank = SpectralOrder(wavelength, np.ones(160), np.full(160, 1.0e-3))
    truth = TelluricParameters(
        {"H2O": 0.2}, 0.4, 0.0, 3.0, jnp.array([0.01, 0.0, 0.0]), np.log(1.0e-5)
    )
    flux = np.asarray(model.predict(blank, truth))
    order = SpectralOrder(wavelength, flux, np.full(160, 1.0e-3))
    bounds = {
        "H2O": (-1.0, 1.0),
        "velocity_kms": (-3.0, 3.0),
        "wavelength_stretch": (0.0, 0.0),
        "lsf_sigma_kms": (1.0, 5.0),
        "continuum_0": (-0.1, 0.1),
        "continuum_1": (-0.1, 0.1),
        "continuum_2": (0.0, 0.0),
        "log_jitter": (np.log(1.0e-6), np.log(0.1)),
    }
    return model, order, bounds


def test_half_the_residual_sum_of_squares_is_the_objective():
    model, order, _ = _jitter_free_fixture()
    objective = OrderObjective(model, order, 3)
    rng = np.random.default_rng(3)
    base = objective.codec.pack(params(scale=0.1))
    for _ in range(4):
        vector = base + rng.normal(scale=0.05, size=base.size)
        value, gradient = objective(vector)
        residuals = objective.residuals(vector)
        np.testing.assert_allclose(0.5 * np.sum(residuals**2), value, rtol=1e-12)
        # and the Jacobian carries the gradient: J^T r
        np.testing.assert_allclose(objective.jacobian(vector).T @ residuals, gradient,
                                   rtol=1e-8, atol=1e-8 * np.max(np.abs(gradient)))


def test_least_squares_solver_reaches_the_lbfgsb_minimum():
    model, order, bounds = _jitter_free_fixture()
    objective = OrderObjective(model, order, 3)
    initial = params(scale=0.0)
    reference = fit_order(model, order, initial, bounds, objective=objective, covariance=False)
    result = fit_order(model, order, initial, bounds, objective=objective, solver="trf")

    assert result.success, result.message
    assert result.objective <= reference.objective + 1e-6
    recovered = np.asarray([result.parameters.log_column_scales["H2O"],
                            result.parameters.velocity_kms, result.parameters.lsf_sigma_kms,
                            result.parameters.continuum_coeffs[0]])
    error = np.abs(recovered - np.asarray([0.2, 0.4, 3.0, 0.01]))
    assert np.all(error <= np.asarray([1.0e-6, 1.0e-5, 1.0e-5, 1.0e-7])), (recovered, error)
    assert result.covariance.shape == (8, 8)
    with pytest.raises(ValueError, match="unknown solver"):
        fit_order(model, order, initial, bounds, objective=objective, solver="newton")


def test_least_squares_covariance_is_the_expected_information():
    model, order, bounds = _jitter_free_fixture()
    objective = OrderObjective(model, order, 3)
    reference = fit_order(model, order, params(scale=0.0), bounds, objective=objective)
    result = fit_order(model, order, params(scale=0.0), bounds, objective=objective,
                       solver="trf")
    names = list(objective.codec.names)
    jitter = names.index("log_jitter")
    vector = objective.codec.pack(result.parameters)

    # Noise-free data: the residuals vanish at the solution, so the expected
    # Hessian is the Hessian for everything the model moves.
    model_part = [i for i, name in enumerate(names)
                  if i != jitter and result.covariance[i, i] > 0.0]
    assert len(model_part) == 5
    np.testing.assert_allclose(np.diag(result.covariance)[model_part],
                               np.diag(reference.covariance)[model_part], rtol=1e-3)
    information = objective.fisher_information(vector)
    assert np.all(information[jitter, np.arange(len(names)) != jitter] == 0.0)
    variance = 1.0e-6 + np.exp(2.0 * vector[jitter])
    expected = 0.5 * 160 * (2.0 * np.exp(2.0 * vector[jitter]) / variance) ** 2
    assert information[jitter, jitter] == pytest.approx(expected, rel=1e-12)


def test_device_solver_reaches_the_trf_minimum_with_the_same_covariance():
    model, order, bounds = _jitter_free_fixture()
    objective = OrderObjective(model, order, 3)
    initial = params(scale=0.0)
    reference = fit_order(model, order, initial, bounds, objective=objective, solver="trf")
    result = fit_order(model, order, initial, bounds, objective=objective, solver="lm")

    assert result.success, result.message
    assert result.message.startswith("lm: ")
    assert result.objective <= reference.objective + 1e-6
    recovered = np.asarray([result.parameters.log_column_scales["H2O"],
                            result.parameters.velocity_kms, result.parameters.lsf_sigma_kms,
                            result.parameters.continuum_coeffs[0]])
    error = np.abs(recovered - np.asarray([0.2, 0.4, 3.0, 0.01]))
    assert np.all(error <= np.asarray([1.0e-6, 1.0e-5, 1.0e-5, 1.0e-7])), (recovered, error)
    # The jitter ends on its lower bound in both, and both leave it out.
    assert result.at_bound == reference.at_bound == ("log_jitter",)
    np.testing.assert_allclose(result.covariance, reference.covariance,
                               rtol=1e-4, atol=1e-6 * np.abs(reference.covariance).max())


def test_batched_device_fits_match_each_frame_fitted_alone():
    model, order, bounds = _jitter_free_fixture()
    rng = np.random.default_rng(11)
    frames = [SpectralOrder(order.wavelength_vacuum_nm,
                            np.asarray(order.flux) * (1.0 + 0.002 * rng.standard_normal(160)),
                            order.uncertainty, zenith_angle_deg=angle)
              for angle in (10.0, 30.0, 45.0)]
    # Each frame its own free set: the second has its velocity pinned, the
    # third a column bound its answer will rest on (its airmass alone puts
    # the scale near -0.15).
    frame_bounds = [dict(bounds), {**bounds, "velocity_kms": (0.4, 0.4)},
                    {**bounds, "H2O": (-1.0, -0.2)}]
    initials = [params(scale=0.0), params(scale=0.0)._replace(velocity_kms=0.4),
                params(scale=0.0)]
    objective = OrderObjective(model, frames[0], 3)
    batched = fit_orders(model, frames, initials, frame_bounds, objective, pad_to=5)
    for frame, initial, bound, together in zip(frames, initials, frame_bounds, batched):
        alone = fit_order(model, frame, initial, bound,
                          objective=objective.rebind(frame), solver="lm")
        assert together.success and alone.success, (together.message, alone.message)
        assert together.objective == pytest.approx(alone.objective, rel=1e-10)
        np.testing.assert_allclose(objective.codec.pack(together.parameters),
                                   objective.codec.pack(alone.parameters), rtol=1e-8, atol=1e-10)
    assert batched[1].parameters.velocity_kms == 0.4
    assert batched[2].parameters.log_column_scales["H2O"] == pytest.approx(-0.2)
    assert "H2O" in batched[2].at_bound


def test_device_solver_rejects_non_finite_trial_points():
    from tellurix.levenberg_marquardt import bounded_levenberg_marquardt

    # Rosenbrock as residuals, undefined beyond x0 = 1.5: an undamped first
    # step from (-1.2, 1) overshoots into it.
    def residual_and_jacobian(x):
        def residual(x):
            value = jnp.stack([10.0 * (x[1] - x[0] ** 2), 1.0 - x[0]])
            return jnp.where(x[0] > 1.5, jnp.nan, value)
        return residual(x), jax.jacfwd(residual)(x)

    solved = jax.jit(lambda x0: bounded_levenberg_marquardt(
        residual_and_jacobian, x0, jnp.array([-5.0, -5.0]), jnp.array([5.0, 5.0]),
        initial_damping=1.0e-8))(jnp.array([-1.2, 1.0]))
    assert int(solved["status"]) > 0
    np.testing.assert_allclose(np.asarray(solved["x"]), [1.0, 1.0], atol=1e-8)
    # A bound the minimum lies beyond: the answer rests on it.
    solved = bounded_levenberg_marquardt(
        residual_and_jacobian, jnp.array([-1.2, 1.0]), jnp.array([-5.0, -5.0]),
        jnp.array([0.5, 5.0]))
    assert int(solved["status"]) > 0
    np.testing.assert_allclose(np.asarray(solved["x"]), [0.5, 0.25], atol=1e-8)


def test_device_solver_holds_a_bound_parameter_whose_step_points_outward():
    from tellurix.levenberg_marquardt import bounded_levenberg_marquardt

    # Two parameters correlated at 0.99, the second on its upper bound. Its
    # gradient points inward (descent lowers it), yet the coupled Gauss-Newton
    # step raises it, so clipping that step leaves one the model says goes
    # uphill. That rejected every other step on IGRINS K95; held and re-solved,
    # the first step is taken.
    curvature = np.array([[1.0, 0.99], [0.99, 1.0]])
    design = np.linalg.cholesky(curvature).T
    start = np.array([0.0, 1.0])
    target = np.linalg.solve(design.T, curvature @ start - np.array([1.0, 0.1]))

    def residual_and_jacobian(x):
        return jnp.asarray(design) @ x - jnp.asarray(target), jnp.asarray(design)

    lower, upper = jnp.array([-100.0, -100.0]), jnp.array([100.0, 1.0])
    first = bounded_levenberg_marquardt(residual_and_jacobian, jnp.asarray(start), lower, upper,
                                        max_evaluations=2)
    assert int(first["accepted"]) == 1
    solved = bounded_levenberg_marquardt(residual_and_jacobian, jnp.asarray(start), lower, upper)
    assert int(solved["status"]) > 0 and int(solved["evaluations"]) <= 6
    np.testing.assert_allclose(np.asarray(solved["x"]), [-1.0, 1.0], atol=1e-10)


def test_a_proportional_jitter_scales_with_the_model_and_keeps_its_information_exact():
    model, order, bounds = _jitter_free_fixture()
    rng = np.random.default_rng(3)
    noisy = SpectralOrder(order.wavelength_vacuum_nm,
                          np.asarray(order.flux) * (1.0 + 0.004 * rng.standard_normal(160)),
                          order.uncertainty)
    objective = OrderObjective(model, noisy, 3, jitter="proportional")
    vector = objective.codec.pack(params(scale=0.15)._replace(log_jitter=np.log(3.0e-3)))
    names = list(objective.codec.names)
    jitter = names.index("log_jitter")

    def mean(v):
        return model.predict(noisy, objective.codec.unpack(v),
                             zenith_angle_deg=noisy.zenith_angle_deg)

    mu = np.asarray(mean(vector))
    scale = np.exp(2.0 * vector[jitter])
    variance = 1.0e-6 + scale * mu**2
    flux = np.asarray(noisy.flux)
    expected_value = 0.5 * np.sum((flux - mu) ** 2 / variance + np.log(variance / 1.0e-6))
    assert objective(vector)[0] == pytest.approx(expected_value, rel=1e-12)
    assert 0.5 * np.sum(objective.residuals(vector) ** 2) == pytest.approx(expected_value,
                                                                            rel=1e-12)

    # The model is in the variance, so the information has cross terms.
    dmu = np.asarray(jax.jacfwd(mean)(jnp.asarray(vector)))
    dv = 2.0 * scale * mu[:, None] * dmu
    dv[:, jitter] = 2.0 * scale * mu**2
    expected = (dmu.T @ (dmu / variance[:, None])
                + 0.5 * dv.T @ (dv / variance[:, None] ** 2))
    information = objective.fisher_information(vector)
    np.testing.assert_allclose(information, expected, rtol=1e-8, atol=1e-8 * np.abs(expected).max())
    assert np.any(information[jitter, np.arange(len(names)) != jitter] != 0.0)

    result = fit_order(model, noisy, params(scale=0.0), bounds, objective=objective,
                       solver="trf")
    assert result.parameters.log_column_scales["H2O"] == pytest.approx(0.2, abs=0.02)
    with pytest.raises(ValueError, match="jitter must be"):
        OrderObjective(model, noisy, 3, jitter="additive")


def test_products_with_given_cross_sections_match_a_model_built_on_them():
    model, nu = make_model()
    wavelength = np.linspace(1.0e7 / nu[-20], 1.0e7 / nu[20], 100)
    order = SpectralOrder(wavelength, np.ones(100), np.full(100, 0.002), zenith_angle_deg=30.0)
    objective = OrderObjective(model, order, 3)
    vector = objective.codec.pack(params(scale=0.2))
    line = np.exp(-0.5 * ((nu - 4306.0) / 0.05) ** 2) * 3.0e-23
    given = {"H2O": np.vstack([line, 0.7 * line])}

    flux, transmission = objective.products(vector, cross_sections=given)
    rebuilt = TelluricModel(model.profile, nu, ArrayOpacityBackend(given))
    parameters = objective.codec.unpack(vector)
    np.testing.assert_allclose(flux, np.asarray(rebuilt.predict(order, parameters)), rtol=1e-13)
    np.testing.assert_allclose(transmission, np.asarray(rebuilt.transmission(parameters, 30.0)),
                               rtol=1e-13)
    # and the model's own cross sections reproduce the ordinary products
    own, own_transmission = objective.products(vector, cross_sections=model.opacity.values)
    plain, plain_transmission = objective.products(vector)
    np.testing.assert_allclose(own, plain, rtol=1e-13)
    np.testing.assert_allclose(own_transmission, plain_transmission, rtol=1e-13)
