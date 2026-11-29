"""O3 from ERA5 levels merged into a trace set, with no network."""

import functools

import numpy as np
from tellurix.era5 import build_era5_profile, with_era5_ozone
from tellurix.site_profile import DEFAULT_EDGES_KM, EPOCH_DRY_VMR, afgl_dry_vmr
from test_era5 import _column


def _ozone(column):
    """A Chapman-like layer peaking near 25 km, top down like the column."""

    h = column["height_m"] / 1000.0
    return 8.0e-6 * np.exp(-0.5 * ((h - 25.0) / 7.0) ** 2) + 2.0e-8


def test_inside_era5_levels_o3_is_era5_and_nothing_else_moves():
    column = _column()
    base = functools.partial(afgl_dry_vmr, "midlatitude_winter", epoch="1990")
    merged = with_era5_ozone(base, column, _ozone(column))
    altitude = np.linspace(2.0, 40.0, 77)
    got, want = merged(altitude), base(altitude)
    assert got.keys() == want.keys()
    for name in want:
        if name != "O3":
            np.testing.assert_array_equal(got[name], want[name])
    order = np.argsort(column["height_m"])
    expected = np.exp(np.interp(altitude, column["height_m"][order] / 1000.0,
                                np.log(_ozone(column)[order])))
    np.testing.assert_allclose(got["O3"], expected, rtol=1e-12)


def test_above_era5_the_base_shape_continues_from_era5s_top():
    column = _column()
    base = functools.partial(afgl_dry_vmr, "midlatitude_winter", epoch="1990")
    merged = with_era5_ozone(base, column, _ozone(column))
    top_km = column["height_m"].max() / 1000.0
    altitude = np.array([top_km - 1e-6, top_km + 5.0, top_km + 10.0])
    got, afgl = merged(altitude)["O3"], base(altitude)["O3"]
    # Continuous at ERA5's top, and the AFGL ratio between the two higher points kept.
    np.testing.assert_allclose(got[0], _ozone(column)[0], rtol=1e-5)
    np.testing.assert_allclose(got[2] / got[1], afgl[2] / afgl[1], rtol=1e-12)


def test_a_constant_set_without_o3_gains_it():
    column = _column()
    merged = with_era5_ozone(EPOCH_DRY_VMR["2020"], column, _ozone(column))
    altitude = np.linspace(2.0, 30.0, 5)
    got = merged(altitude)
    assert set(got) == set(EPOCH_DRY_VMR["2020"]) | {"O3"}
    np.testing.assert_array_equal(got["CO2"], np.full(5, EPOCH_DRY_VMR["2020"]["CO2"]))


def test_a_profile_built_with_era5_ozone_differs_only_in_o3():
    column = _column()
    base = functools.partial(afgl_dry_vmr, "midlatitude_winter", epoch="1990")
    merged = with_era5_ozone(base, column, _ozone(column))
    for layering in ("weighted", "centre"):
        a = build_era5_profile(column, 780.0, 2.1, base, DEFAULT_EDGES_KM, layering=layering)
        b = build_era5_profile(column, 780.0, 2.1, merged, DEFAULT_EDGES_KM, layering=layering)
        for name in a:
            if name != "O3" and not name.startswith("_"):
                np.testing.assert_allclose(b[name], a[name], rtol=1e-12, err_msg=name)
        assert not np.allclose(b["O3"], a["O3"])
