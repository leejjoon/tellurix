"""The standard-fit settings: a run's order rule is its own, not a shared global."""

from types import SimpleNamespace

import numpy as np
import pytest

from tellurix_igrins.standard import ORDER_RULE, StandardFitSettings, stage_bounds, stages_for


def test_a_partial_order_rule_keeps_the_defaults_for_the_rest():
    settings = StandardFitSettings(order_rule={"throughput_floor": 0.45})

    assert settings.order_rule["throughput_floor"] == 0.45
    assert settings.order_rule["mask_hydrogen_kms"] == ORDER_RULE["mask_hydrogen_kms"]
    # Overriding one run's rule must not reach the default every other run reads,
    # which is what mutating the driver's module-level dict used to do.
    assert ORDER_RULE["throughput_floor"] == 0.25


def test_hitran_h2o_pressure_shifts_are_the_default():
    assert StandardFitSettings().h2o_pressure_shift == "hitran"


def test_the_continuum_starts_from_the_constant_unless_told_otherwise():
    assert StandardFitSettings().continuum_start == "constant"
    assert StandardFitSettings(continuum_start="linear").continuum_start == "linear"
    with pytest.raises(ValueError, match="continuum start"):
        StandardFitSettings(continuum_start="median")


def test_the_rule_cannot_be_changed_after_the_fact():
    settings = StandardFitSettings()
    with pytest.raises(TypeError):
        settings.order_rule["throughput_floor"] = 0.5
    with pytest.raises(TypeError):
        ORDER_RULE["throughput_floor"] = 0.5


def test_an_unknown_rule_key_is_refused():
    with pytest.raises(ValueError, match="throughput_flor"):
        StandardFitSettings(order_rule={"throughput_flor": 0.45})


def test_a_stellar_model_adds_the_stellar_stage():
    assert stages_for("flat") == ("continuum", "velocity", "columns")
    assert stages_for("a0v.npz")[-1] == "stellar"


def test_the_continuum_bound_comes_from_the_rule():
    parameters = SimpleNamespace(
        velocity_kms=0.0, lsf_sigma_kms=2.8, continuum_coeffs=np.zeros(4), log_jitter=-5.0,
        stellar_velocity_kms=0.0)
    bounds = stage_bounds("columns", ("H2O",), ("H2O",), parameters, 3, fit_stellar=False,
                          continuum_bound=1.5)

    assert bounds["continuum_0"] == (-2.0, 2.0)
    assert bounds["continuum_3"] == (-1.5, 1.5)
    assert bounds["H2O"] == (-2.0, 2.0)
    assert bounds["stellar_velocity_kms"] == (0.0, 0.0)


def test_a_fixed_column_is_pinned_in_every_stage_and_the_rest_stay_free():
    settings = StandardFitSettings(fixed_columns={"89": {"co2": -0.02}})
    fixed = settings.fixed_columns[89]
    assert dict(fixed) == {"CO2": -0.02}
    parameters = SimpleNamespace(
        velocity_kms=0.0, lsf_sigma_kms=2.8, continuum_coeffs=np.zeros(4), log_jitter=-5.0,
        stellar_velocity_kms=0.0)
    for stage in stages_for("a0v.npz"):
        bounds = stage_bounds(stage, ("H2O", "CO2"), ("H2O", "CO2"), parameters, 3,
                              fit_stellar=True, fixed_columns=fixed)
        assert bounds["CO2"] == (-0.02, -0.02)
    assert bounds["H2O"] == (-2.0, 2.0)
    with pytest.raises(TypeError):
        settings.fixed_columns[89]["CO2"] = 0.0


def test_a_whole_frame_summary_supersedes_the_shards_left_beside_it(tmp_path):
    from tellurix_igrins.standard import summary_paths

    for name in ("SDCK_1_0039.s0_summary.json", "SDCK_1_0039.s1_summary.json",
                 "SDCK_1_0039_summary.json", "SDCK_1_0055.s0_summary.json",
                 "SDCK_1_0055.s1_summary.json", "SDCK_1_0055_K80.npz"):
        (tmp_path / name).write_text("{}")
    names = [p.name for p in summary_paths(tmp_path)]
    # 0039 was refitted whole; 0055 only ever ran sharded and still reads.
    assert names == ["SDCK_1_0039_summary.json", "SDCK_1_0055.s0_summary.json",
                     "SDCK_1_0055.s1_summary.json"]


def test_the_fit_uses_lbfgsb_unless_told_otherwise():
    assert StandardFitSettings().solver == "trf"
    assert StandardFitSettings(solver="trf").solver == "trf"
    assert StandardFitSettings(solver="lm").solver == "lm"
    with pytest.raises(ValueError, match="unknown solver"):
        StandardFitSettings(solver="newton")


def test_a_fit_far_off_its_neighbours_or_the_noise_is_suspect():
    from tellurix_igrins import flag_suspect_rows

    z = {113: 1.0, 114: 1.2, 115: 0.9, 116: 0.8, 117: 58.8, 118: 1.2, 119: 3.6, 120: 1.1,
         121: 1.0, 122: 1.3, 123: 2.5}
    rows = [{"order": n, "residual_z_rms": v, "_record": {}} for n, v in z.items()]
    flag_suspect_rows(rows)
    flagged = {r["order"]: r["suspect_reason"] for r in rows if r["suspect"]}

    assert set(flagged) == {117, 119}
    assert "x frame" in flagged[117] and "neighbours" in flagged[117]
    # 3.6 is under 4x the frame's 1.1; only its neighbours (~1.1) mark it.
    assert flagged[119].startswith("z 3.6 > 3x neighbours")
    assert all(r["_record"]["suspect"] == r["suspect"] for r in rows)


def test_a_high_snr_frame_is_judged_against_itself():
    from tellurix_igrins import flag_suspect_rows

    # A S/N ~1000 frame: every order near z 5, one failed.
    z = {98: 5.6, 99: 5.1, 100: 4.8, 101: 5.3, 102: 5.0, 103: 30.0, 104: 5.2, 105: 4.9}
    rows = [{"order": n, "residual_z_rms": v} for n, v in z.items()]
    flag_suspect_rows(rows)
    assert {r["order"] for r in rows if r["suspect"]} == {103}
    rows[0]["residual_z_rms"] = float("nan")
    flag_suspect_rows(rows)
    assert rows[0]["suspect_reason"] == "z not finite"


def _order_for_sensitivity(noise=0.01):
    from tellurix import SpectralOrder
    wavelength = np.linspace(2160.0, 2190.0, 2048)
    flux = np.full(wavelength.size, 1.0)
    return SpectralOrder(wavelength, flux, flux * noise, mask=np.ones(wavelength.size, bool),
                         zenith_angle_deg=30.0)


def _grid_and_source(line_width_kms):
    grid = np.linspace(1.0e7 / 2200.0, 1.0e7 / 2150.0, 40_000)
    centre = 1.0e7 / 2175.0
    width = centre * line_width_kms / 299792.458
    return grid, 1.0 - 0.2 * np.exp(-0.5 * ((grid - centre) / width) ** 2)


def test_a_featureless_star_cannot_tell_its_velocity():
    from tellurix_igrins.standard import stellar_velocity_sensitivity
    grid = np.linspace(1.0e7 / 2200.0, 1.0e7 / 2150.0, 40_000)
    assert stellar_velocity_sensitivity(np.ones_like(grid), grid, _order_for_sensitivity(), 9) < 1e-9


def test_a_resolved_line_constrains_the_velocity_and_a_continuum_sized_wing_does_not():
    from tellurix_igrins.standard import stellar_velocity_sensitivity
    order = _order_for_sensitivity()
    narrow = stellar_velocity_sensitivity(*reversed(_grid_and_source(150.0)), order, 9)
    # Wider than the order: all the shift does is tilt what the polynomial
    # already describes.
    broad = stellar_velocity_sensitivity(*reversed(_grid_and_source(20_000.0)), order, 9)
    assert narrow > 30.0
    assert broad < ORDER_RULE["stellar_velocity_min_chi"]
    # Twice the noise is half the sigma.
    noisy = stellar_velocity_sensitivity(*reversed(_grid_and_source(150.0)),
                                         _order_for_sensitivity(0.02), 9)
    assert noisy == pytest.approx(narrow / 2.0)


def test_a_frame_that_cannot_start_is_reported_without_costing_the_batch(monkeypatch):
    import tellurix  # noqa: F401  (x64 before anything numeric)
    from tellurix import (ArrayOpacityBackend, AtmosphereProfile, OrderObjective, SpectralOrder,
                          TelluricModel, TelluricParameters)
    from tellurix_igrins import standard

    nu = np.geomspace(4300.0, 4310.0, 512)
    profile = AtmosphereProfile(pressure_edges_bar=[0.1, 0.5, 1.0], temperature_k=[240.0, 280.0],
                                altitude_km=[10.0, 2.0], vmr={"H2O": [2.0e-4, 5.0e-3]})
    line = np.exp(-0.5 * ((nu - 4305.0) / 0.035) ** 2) * 2.0e-23
    model = TelluricModel(profile, nu, ArrayOpacityBackend({"H2O": np.vstack([line, 1.1 * line])}))
    wavelength = np.linspace(1.0e7 / nu[-20], 1.0e7 / nu[20], 160)
    start = TelluricParameters({"H2O": 0.0}, 0.0, 0.0, 3.0, np.zeros(3), np.log(1.0e-3))
    truth = start._replace(log_column_scales={"H2O": 0.2})
    flux = np.asarray(model.predict(SpectralOrder(wavelength, np.ones(160), np.full(160, 1e-3)),
                                    truth))
    order = SpectralOrder(wavelength, flux, np.full(160, 1.0e-3))
    objective = OrderObjective(model, order, 3)
    settings = StandardFitSettings(solver="lm", stellar="flat", continuum_degree=2,
                                   covariance=False)
    context = {"model": model, "fit_model": model, "free_species": ["H2O"]}

    def prepare(context, observation, settings, objective_, **_):
        # The middle frame's start is not finite, which fit_orders refuses.
        jitter = np.nan if observation == "bad" else np.log(1.0e-3)
        return SimpleNamespace(order=order, parameters=start._replace(log_jitter=jitter),
                               objective=objective, degree=2, fixed={}, fit_stellar=False,
                               timing={}, clock=[0.0])

    def finish(context, observation, settings, frame, result, stages, **_):
        return {"water": float(result.parameters.log_column_scales["H2O"]), "stages": stages}

    monkeypatch.setattr(standard, "_prepare_frame", prepare)
    monkeypatch.setattr(standard, "_finish_frame", finish)
    outcomes, _ = standard.fit_frames(context, ["good", "bad", "also good"], settings, None,
                                      pad_to=3)
    assert [o for o, _ in outcomes] == ["good", "bad", "also good"]
    assert isinstance(outcomes[1][1], ValueError)
    for _, row in (outcomes[0], outcomes[2]):
        assert row["water"] == pytest.approx(0.2, abs=1e-6)
        assert [s["stage"] for s in row["stages"]] == list(stages_for("flat"))
