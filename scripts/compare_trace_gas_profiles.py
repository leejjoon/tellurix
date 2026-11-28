#!/usr/bin/env python
"""Does the vertical shape of the trace gases matter once their columns are fitted?

The non-water gases come from the 1986 AFGL tables (Kitt Peak FTS profiles) or
are held at constant mixing ratios (IGRINS and DCT profiles). A fitted column
scale absorbs an error in a gas's total but not in where along the path it
sits, which sets its line widths. This builds pairs of profiles that differ in
one gas's shape only -- same ERA5 column, same 12 edges, same air-weighted
layering -- treats one as the truth, fits the other to it with every species'
column scale and a linear continuum, and reports what is left. Writes
``docs/trace_gas_profile_comparison.json``.

Pairs:

- Kitt Peak 1990-12-18 (the NSO solar FTS epoch), AFGL midlatitude-winter trace
  set at 1990 abundances, FTS resolution (0.01753 cm-1 FWHM), air mass 2:
  ``o3_era5``    O3 from ERA5 instead of AFGL (a different plausible shape,
                 not the truth);
  ``o3_top``     the same ERA5 O3 with two more layers to ~48 km above sea
                 level, i.e. what the 30 km-above-site top truncates;
  ``ch4_n2o_constant``  CH4 and N2O at constant surface values instead of
                 the AFGL shape.
- IGRINS nights (DCT 2018-12, McDonald 2017-04), the production six-gas set
  (2020, constant ratios), R=45,000, air mass 1.5:
  ``o3_present`` AFGL O3 added where production carries none;
  ``ch4_n2o_afgl``  CH4 and N2O with the AFGL shape instead of constant.

The ERA5 ozone fetch lives here, not in ``tellurix.era5``, until a result
justifies a package change.

    UV_CACHE_DIR=.uv-cache uv run python scripts/compare_trace_gas_profiles.py
"""

from __future__ import annotations

import argparse
import functools
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import tellurix  # noqa: F401  (x64 before exojax)
import jax.numpy as jnp
from scipy.optimize import least_squares

from tellurix import (
    AERLineDatabase, AtmosphereProfile, DataPaths, ExoJAXOpacityBackend, constant_velocity_grid,
    trim_wavenumber_grid,
)
from tellurix.era5 import (
    ARCO_ERA5, EPOCH, build_era5_profile, fetch_column, station_pressure_from_era5,
)
from tellurix.site_profile import DEFAULT_EDGES_KM, EPOCH_DRY_VMR, afgl_dry_vmr

MOLECULE_IDS = {"H2O": 1, "CO2": 2, "O3": 3, "N2O": 4, "CO": 5, "CH4": 6, "O2": 7, "OCS": 19}
SAMPLES_PER_RESOLUTION = 4.0
FTS_FWHM_CM1 = 0.01753
EXTENDED_EDGES_KM = DEFAULT_EDGES_KM + (38.0, 46.0)
# Optical depth below which a species is left out of a window.
MIN_TAU = 1.0e-4
_AIR_G_MOL, _O3_G_MOL = 28.9647, 47.9982
_DU_KG_M2 = 2.1415e-5

KITT_PEAK = {"era5_time": "1990-12-18T18:00", "latitude": 31.958, "longitude": -111.598,
             "site_altitude_km": 2.096, "airmass": 2.0, "afgl": "midlatitude_winter",
             "epoch": "1990",
             # The FTS noise is ~0.0013 per pixel in continuum units (the reference
             # fit, docs/solar_fts_file5_2030.json).
             "noise": 0.0013,
             "windows": ((2030.0, 2060.0), (2095.0, 2125.0), (2190.0, 2220.0),
                         (2555.0, 2585.0), (3000.0, 3030.0), (4300.0, 4330.0))}
IGRINS = {
    "dct_2018": {"era5_time": "2018-12-21T05:00", "latitude": 34.7444, "longitude": -111.4223,
                 "site_altitude_km": 2.360, "station_pressure_hpa": 768.5,
                 "afgl": "midlatitude_winter"},
    "mcdonald_2017": {"era5_time": "2017-04-21T08:00", "latitude": 30.6717,
                      "longitude": -104.0225, "site_altitude_km": 2.077,
                      "station_pressure_hpa": 792.4, "afgl": "midlatitude_summer"},
}
IGRINS_WINDOWS = ((4300.0, 4330.0), (5000.0, 5030.0), (5600.0, 5630.0), (6300.0, 6330.0))
IGRINS_R, IGRINS_AIRMASS = 45_000.0, 1.5


def fetch_ozone(latitude, longitude, when):
    """ERA5 ozone on its 37 levels, as dry-air VMR, plus the total column (DU)."""

    import fsspec
    import zarr

    store = zarr.open_consolidated(fsspec.get_mapper(ARCO_ERA5), mode="r")
    lat = int(np.abs(store["latitude"][:] - latitude).argmin())
    lon = int(np.abs(store["longitude"][:] - (longitude % 360.0)).argmin())
    t = int((when - EPOCH).total_seconds() // 3600)
    mmr = store["ozone_mass_mixing_ratio"][t, :, lat, lon].astype(float)
    total = float(store["total_column_ozone"][t, lat, lon]) / _DU_KG_M2
    # ERA5's mixing ratio is per kg of moist air; the difference from dry air is
    # the water fraction, negligible where ozone lives.
    return mmr * _AIR_G_MOL / _O3_G_MOL, total


def ozone_column_du(level_hpa, vmr, p_bottom_hpa, p_top_hpa=0.0):
    """Ozone between two pressures from level VMRs, integrated in pressure."""

    order = np.argsort(level_hpa)
    p, v = level_hpa[order], vmr[order]
    grid = np.linspace(max(p_top_hpa, p[0]), p_bottom_hpa, 20001)
    vv = np.interp(grid, p, v)
    mass = np.trapezoid(vv * _O3_G_MOL / _AIR_G_MOL, grid * 100.0) / 9.80665  # kg m-2
    return mass / _DU_KG_M2


def with_ozone(base, column, ozone_vmr):
    """``base`` dry VMRs with O3 from ERA5 levels, AFGL's shape above ERA5's top."""

    height_km = column["height_m"] / 1000.0
    order = np.argsort(height_km)
    h, o3 = height_km[order], np.log(np.maximum(ozone_vmr[order], 1e-14))

    def dry(altitude_km):
        out = dict(base(altitude_km))
        afgl = out["O3"]
        inside = altitude_km <= h[-1]
        era5 = np.exp(np.interp(altitude_km, h, o3))
        # Join AFGL to ERA5's top level so the profile is continuous above it.
        top_afgl = float(np.exp(np.interp(h[-1], altitude_km, np.log(afgl)))) if (
            altitude_km.max() > h[-1]) else 1.0
        out["O3"] = np.where(inside, era5, afgl * float(np.exp(o3[-1])) / top_afgl)
        return out

    return dry


def replaced(base, values):
    """``base`` dry VMRs with some species held at constant values."""

    def dry(altitude_km):
        out = dict(base(altitude_km)) if callable(base) else {
            k: np.full_like(altitude_km, v) for k, v in base.items()}
        for k, v in values.items():
            out[k] = v(altitude_km) if callable(v) else np.full_like(altitude_km, v)
        return out

    return dry


def as_profile(layers, species):
    edges = np.concatenate([layers["pressure_top_bar"][:1], layers["pressure_bottom_bar"]])
    return AtmosphereProfile(edges, layers["temperature_k"], layers["altitude_km"],
                             # A gas a profile lacks is carried at zero, so every
                             # profile gives every window's species an optical depth.
                             {s: layers.get(s, np.zeros_like(layers["temperature_k"]))
                              for s in species},
                             layers["mean_molecular_weight_g_mol"], layers["gravity_m_s2"],
                             mean_pressure_bar=layers["pressure_bar"])


def optical_depths(backend, profile):
    pressure = jnp.asarray(profile.pressure_layer_bar)
    species = [s for s in backend.species if s in profile.vmr]
    partial = {s: pressure * jnp.asarray(profile.vmr[s]) for s in species}
    xs = backend.cross_sections(jnp.asarray(profile.temperature_k), pressure, partial)
    return {s: np.asarray(jnp.sum(
        xs[s] * jnp.asarray(profile.air_column_cm2 * profile.vmr[s])[:, None], axis=0))
        for s in species}


def convolve(transmission):
    sigma = SAMPLES_PER_RESOLUTION / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    offsets = np.arange(-int(6 * sigma) - 1, int(6 * sigma) + 2)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    return np.convolve(transmission, kernel / kernel.sum(), "same")


def fit(model_taus, truth_taus, airmass, keep, x, focus=None):
    """Fit ``model_taus``' column scales and a linear continuum to the truth."""

    species = list(model_taus)
    truth = convolve(np.exp(-airmass * sum(truth_taus.values())))

    def model(p):
        tau = sum(np.exp(p[i]) * model_taus[s] for i, s in enumerate(species))
        return convolve(np.exp(-airmass * tau)) * (1.0 + p[-2] + p[-1] * x)

    start = np.zeros(len(species) + 2)
    before = np.abs(model(start) - truth)[keep]
    result = least_squares(lambda p: (model(p) - truth)[keep], start)
    after = np.abs(result.fun)
    out = {"unfitted_p99": float(np.percentile(before, 99)), "unfitted_max": float(before.max()),
           "fitted_p99": float(np.percentile(after, 99)), "fitted_max": float(after.max()),
           "fitted_rms": float(np.sqrt(np.mean(after ** 2))),
           "scales": {s: float(np.exp(result.x[i])) for i, s in enumerate(species)}}
    if focus is not None:
        # Pixels where the changed gas alone absorbs over 1%.
        deep = keep & (1.0 - np.exp(-airmass * sum(truth_taus.get(s, 0.0) for s in focus)) > 0.01)
        if deep.any():
            resid = np.zeros_like(truth)
            resid[keep] = result.fun
            out["focus_pixels"] = int(deep.sum())
            out["focus_rms"] = float(np.sqrt(np.mean(resid[deep] ** 2)))
    return out


def window_backend(paths, v1, v2, resolving_power, species):
    wide = constant_velocity_grid(1.0e7 / v2, 1.0e7 / v1, resolving_power=resolving_power,
                                  samples_per_resolution=SAMPLES_PER_RESOLUTION, margin_cm1=25.0)
    grid = trim_wavenumber_grid(wide, v1, v2, 5.0)
    databases = {}
    for s in species:
        try:
            databases[s] = AERLineDatabase(paths.line_file(s, MOLECULE_IDS[s]), s, (v1, v2),
                                           margin_cm1=25.0)
        except ValueError as exc:
            if "lines found" not in str(exc):
                raise
    backend = ExoJAXOpacityBackend.prepare(
        databases, grid, methods="direct_sparse", temperature_range_k=(150.0, 320.0),
        maximum_pressure_bar=1.0, vectorize_layers=True, pressure_shift=True,
        # O3's ~38,000 lines over 14 layers at FTS resolution do not fit at once.
        layer_chunk_size=2)
    return backend, grid


def run_pairs(paths, profiles, pairs, windows, resolving_power_of, airmass, noise):
    """``pairs``: name -> (model profile key, truth profile key, focus species)."""

    out = {}
    for v1, v2 in windows:
        species = sorted({s for p in profiles.values() for s in p.vmr if s in MOLECULE_IDS})
        backend, grid = window_backend(paths, v1, v2, resolving_power_of(v1, v2), species)
        taus = {k: optical_depths(backend, p) for k, p in profiles.items()}
        peak = {s: float(max(t[s].max() for t in taus.values() if s in t))
                for s in backend.species}
        kept = [s for s, v in peak.items() if v >= MIN_TAU]
        inner = (grid >= v1) & (grid <= v2)
        x = (grid - 0.5 * (v1 + v2)) / (0.5 * (v2 - v1))
        window = {"peak_zenith_tau": peak, "fitted_species": kept}
        for name, (model_key, truth_key, focus) in pairs.items():
            model = {s: taus[model_key].get(s, np.zeros_like(grid)) for s in kept}
            truth = {s: taus[truth_key][s] for s in kept if s in taus[truth_key]}
            reference = convolve(np.exp(-airmass * sum(truth.values())))
            keep = inner & (reference > 0.05)
            # A species the model lacks entirely cannot be scaled up from zero.
            model = {s: t for s, t in model.items() if t.any()}
            r = fit(model, truth, airmass, keep, x, focus)
            r["fitted_p99_over_noise"] = r["fitted_p99"] / noise
            window[name] = r
        print(f"  {v1:.0f}-{v2:.0f} peak tau", {s: round(v, 4) for s, v in peak.items()},
              {k: (round(v["fitted_p99"], 5), round(v.get("focus_rms", 0.0), 5))
               for k, v in window.items() if isinstance(v, dict) and "fitted_p99" in v},
              flush=True)
        out[f"{v1:.0f}-{v2:.0f}"] = window
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path,
                        default=Path("docs/trace_gas_profile_comparison.json"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    paths = DataPaths.bootstrapped(root)
    results = {}

    # Kitt Peak FTS.
    case = KITT_PEAK
    when = datetime.fromisoformat(case["era5_time"]).replace(tzinfo=timezone.utc)
    column = fetch_column(case["latitude"], case["longitude"], when)
    ozone_vmr, total_du = fetch_ozone(case["latitude"], case["longitude"], when)
    station_hpa = station_pressure_from_era5(column, case["site_altitude_km"])
    afgl = functools.partial(afgl_dry_vmr, case["afgl"], epoch=case["epoch"])
    era5_o3 = with_ozone(afgl, column, ozone_vmr)
    surface = EPOCH_DRY_VMR[case["epoch"]]
    constant = replaced(afgl, {"CH4": surface["CH4"], "N2O": surface["N2O"]})

    def build(dry, edges=DEFAULT_EDGES_KM):
        return build_era5_profile(column, station_hpa, case["site_altitude_km"], dry, edges)

    layers = {"afgl": build(afgl), "o3_era5": build(era5_o3),
              "o3_era5_extended": build(era5_o3, EXTENDED_EDGES_KM),
              "ch4_n2o_constant": build(constant)}
    species = tuple(MOLECULE_IDS)
    profiles = {k: as_profile(v, species) for k, v in layers.items()}

    def du(p):
        return float(np.sum(p.air_column_cm2 * p.vmr["O3"]) / 2.6867e16)

    p_top_hpa = float(layers["afgl"]["pressure_top_bar"][0] * 1000.0)
    ozone_check = {
        "era5_total_column_du": total_du,
        "era5_levels_station_to_1hpa_du": ozone_column_du(column["level_hpa"], ozone_vmr,
                                                          station_hpa),
        "era5_levels_above_profile_top_du": ozone_column_du(column["level_hpa"], ozone_vmr,
                                                            p_top_hpa),
        "profile_top_hpa": p_top_hpa,
        "layered_du": {k: du(p) for k, p in profiles.items()},
    }
    print("Kitt Peak ozone", json.dumps(ozone_check), flush=True)
    pairs = {
        "o3_era5": ("afgl", "o3_era5", ("O3",)),
        "o3_top": ("o3_era5", "o3_era5_extended", ("O3",)),
        "ch4_n2o_constant": ("afgl", "ch4_n2o_constant", ("CH4", "N2O")),
    }
    results["kitt_peak_19901218"] = {
        "ozone": ozone_check, "station_pressure_hpa": station_hpa,
        "windows": run_pairs(paths, profiles, pairs, case["windows"],
                             lambda v1, v2: 0.5 * (v1 + v2) / FTS_FWHM_CM1,
                             case["airmass"], case["noise"])}
    write_report(root / args.output, results)

    # IGRINS nights: production is constant ratios with no O3.
    dry = EPOCH_DRY_VMR["2020"]
    for name, case in IGRINS.items():
        when = datetime.fromisoformat(case["era5_time"]).replace(tzinfo=timezone.utc)
        column = fetch_column(case["latitude"], case["longitude"], when)
        afgl = functools.partial(afgl_dry_vmr, case["afgl"], epoch="2020")
        production = replaced(dry, {})
        with_o3 = replaced(dry, {"O3": lambda a, f=afgl: f(a)["O3"]})
        afgl_shape = replaced(dry, {"CH4": lambda a, f=afgl: f(a)["CH4"],
                                    "N2O": lambda a, f=afgl: f(a)["N2O"]})

        def build(d):
            return build_era5_profile(column, case["station_pressure_hpa"],
                                      case["site_altitude_km"], d, DEFAULT_EDGES_KM)

        profiles = {k: as_profile(build(d), species) for k, d in
                    {"production": production, "o3_present": with_o3,
                     "ch4_n2o_afgl": afgl_shape}.items()}
        print(name, flush=True)
        pairs = {"o3_present": ("production", "o3_present", ("O3",)),
                 "ch4_n2o_afgl": ("production", "ch4_n2o_afgl", ("CH4", "N2O"))}
        results[name] = {"windows": run_pairs(paths, profiles, pairs, IGRINS_WINDOWS,
                                              lambda v1, v2: IGRINS_R, IGRINS_AIRMASS,
                                              noise=0.01)}
        write_report(root / args.output, results)

    write_report(root / args.output, results)


def write_report(output, results):
    report = {
        "description": __doc__.split("\n\n")[1].replace("\n", " "),
        "generated_by": "scripts/compare_trace_gas_profiles.py",
        "measured": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "edges_km_above_site": list(DEFAULT_EDGES_KM),
        "extended_edges_km_above_site": list(EXTENDED_EDGES_KM),
        "metric": ("absolute transmission error where the truth exceeds 0.05, after fitting "
                   "every species' column scale and a linear continuum; focus_rms is over "
                   "pixels where the changed gas alone absorbs over 1%"),
        "noise_reference": {"fts": KITT_PEAK["noise"], "igrins_nominal": 0.01},
        "results": results,
    }
    output.write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {output}", flush=True)


if __name__ == "__main__":
    main()
