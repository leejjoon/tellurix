#!/usr/bin/env python
"""Per feature, the effective pressure: how much of an air-shift error its measured offset holds.

For the H2O position table (docs/line_intensity_corrections.md, "H2O positions"). The fits
move a line in each layer by ``delta_air * (P / 1 atm) * (296 K / T)``
(``tellurix.direct``, LBLRTM's scaling). An error ``d`` in ``delta_air`` therefore shows
in a feature's measured offset as ``d * P_eff * c / nu``, with ``P_eff`` (atm) a weighted
mean of that scale factor over the layers the feature absorbs in. It is not a pure
pressure: the 296/T factor puts it ~6% above the weighted pressure at Kitt Peak, which is given too
(``thin_pressure_atm``, with ``thin_temperature_k``). Two weightings:

* ``thin``: each layer by its share of the members' integrated optical depth,
  ``N_H2O * S(T)`` -- right for a weak line;
* ``response``: the measurement itself. The members are built layer by layer as Voigt
  lines in the fit's atmosphere (profile, air mass, fitted H2O column, widths), with the
  other H2O lines within ``WINDOW_CM1``, convolved with the instrument, and sampled;
  then every member's ``delta_air`` is raised by ``DELTA_STEP`` and
  ``tellurix_fts.line_depth.shift_and_scale`` measures the move on the same pixels
  ``feature_measurements`` would use. ``P_eff`` is move / (DELTA_STEP * c / nu). It
  includes saturation, which weights the warmer, broader low layers differently.

A table offset is a mean over its training fits, so its ``P_eff`` is the mean over the
fits that measured it. Each fit is ``NAME=SUMMARY_JSON``: its profile, air mass and
instrument width come from the fit's summary, the H2O column from the page the feature
is on. An echelle set is ``NAME=SUMMARY_GLOB@R:PIXEL_KMS:CORE:SHIFT`` (Gaussian
resolving power, pixel spacing; windows as in scripts/measure_echelle_offsets.py), one
summary per co-added group.

Not modelled: the page median is subtracted from every offset, so a shift error common
to a whole page does not show; P_eff applies to the part of a feature's error that is
its own. Slant path is plane-parallel, as in the fits.

    UV_CACHE_DIR=.uv-cache uv run python scripts/feature_effective_pressure.py \\
        --table data/line_offset/held_out_wallace.npz \\
        --fit j83_2=data/corrected/solar/step3_iter1/ftsspec_830626_2_summary.json \\
        --fit j83_3=data/corrected/solar/step3_iter1/ftsspec_830626_3_summary.json \\
        --fit niratl=data/corrected/solar/step3_iter1/niratl_summary.json \\
        --echelle 'espresso_zetoph=data/corrected/echelle/zet_oph_60471/espresso_zet_oph_60471_g*_summary.json@190000:0.5:0.05:0.1' \\
        --atm-check docs/hitran2024_position_check.json --output docs/feature_effective_pressure.json

``--from-json`` re-runs only the summary (the table's P_eff per feature, the air-shift
error it implies, an echelle set's P_eff over the table's, ATM's shift differences at
each feature's P_eff) on an earlier output.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import wofz

ROOT = Path(__file__).resolve().parents[1]
C_MS = 299792458.0
C2 = 1.4387769  # cm K
T_REF = 296.0
ATM_BAR = 1.01325
AMU_G = 1.66053907e-24
K_B = 1.380649e-16
H2O_MASS = {1: 18.0106, 2: 20.0148, 3: 19.0148, 4: 19.0168, 5: 21.0211, 6: 20.0211, 7: 22.0274}
WINDOW_CM1 = 0.4   # half-width of the synthetic window
STEP_CM1 = 0.0005  # its grid
DELTA_STEP = 0.005  # cm-1/atm added to every member's air shift
BLEND_LIMIT = 0.2   # |response / thin - 1| above which a feature is flagged as blended


_STRENGTH: dict = {}


def layer_strength(db, rows, temperature):
    """S(T) of database rows at each layer temperature: (layers, lines), cached per atmosphere."""
    key = (id(db), tuple(np.round(temperature, 6)))
    if key not in _STRENGTH:
        s0 = np.asarray(db.line_strength_ref_original)
        e, nu = np.asarray(db.elower), np.asarray(db.nu_lines)
        out = []
        for t in temperature:
            q = np.asarray(db.qr_interp(None, float(t), T_REF))
            out.append(s0 / q * np.exp(-C2 * e * (1.0 / t - 1.0 / T_REF))
                       * (1.0 - np.exp(-C2 * nu / t)) / (1.0 - np.exp(-C2 * nu / T_REF)))
        _STRENGTH[key] = np.array(out)
    return _STRENGTH[key][:, rows]


def tau_grid(db, rows, grid, state, extra_shift=None):
    """Slant optical depth on ``grid`` of database ``rows``, summed over layers."""
    p, t, column = state["pressure_bar"], state["temperature_k"], state["slant_h2o_cm2"]
    nu = np.asarray(db.nu_lines)[rows]
    strength = layer_strength(db, rows, t)
    delta = np.asarray(db.delta_air)[rows] + (0.0 if extra_shift is None else extra_shift)
    mass = np.array([H2O_MASS.get(int(i), 18.0) for i in np.asarray(db.isoid)[rows]]) * AMU_G
    tau = np.zeros_like(grid)
    for layer in range(p.size):
        scale = (p[layer] / ATM_BAR) * (T_REF / t[layer])
        centre = nu + delta * scale
        lorentz = np.asarray(db.gamma_air)[rows] * (T_REF / t[layer]) ** np.asarray(db.n_air)[rows] * p[layer] / ATM_BAR
        doppler = nu * np.sqrt(K_B * t[layer] / mass) / (C_MS * 100.0)  # Gaussian sigma, cm-1
        z = ((grid[None, :] - centre[:, None]) + 1j * lorentz[:, None]) / (doppler[:, None] * np.sqrt(2.0))
        profile = wofz(z).real / (doppler[:, None] * np.sqrt(2.0 * np.pi))
        tau += column[layer] * (strength[layer][:, None] * profile).sum(axis=0)
    return tau


def thin_weight(db, rows, state):
    """For a weak line, with each layer weighted by its integrated optical depth: P_eff
    (the mean of the shift's scale factor), and the mean pressure (atm) and temperature."""
    p, t, column = state["pressure_bar"], state["temperature_k"], state["slant_h2o_cm2"]
    weight = column[:, None] * layer_strength(db, rows, t)  # (layers, lines)
    weight = weight.sum(axis=1) / weight.sum()
    return (float(weight @ ((p / ATM_BAR) * (T_REF / t))), float(weight @ (p / ATM_BAR)), float(weight @ t))


def measured_response(db, members, neighbours, centre, state, instrument, core_cm1, shift_cm1):
    """P_eff from the measurement: the offset a DELTA_STEP on the members produces."""
    from tellurix_fts.line_depth import MIN_PIXELS, shift_and_scale

    grid = np.arange(centre - WINDOW_CM1, centre + WINDOW_CM1, STEP_CM1)
    background = tau_grid(db, neighbours, grid, state) if len(neighbours) else 0.0
    base = np.exp(-(background + tau_grid(db, members, grid, state)))
    moved = np.exp(-(background + tau_grid(db, members, grid, state, extra_shift=DELTA_STEP)))
    sigma = instrument["fwhm_cm1"](centre) / 2.3548
    kernel_x = np.arange(-5 * sigma, 5 * sigma + STEP_CM1, STEP_CM1)
    kernel = np.exp(-0.5 * (kernel_x / sigma) ** 2)
    kernel /= kernel.sum()
    base, moved = (np.convolve(x, kernel, mode="same") for x in (base, moved))
    edge = kernel_x.size
    pixels = np.arange(grid[edge], grid[-edge], instrument["pixel_cm1"](centre))
    model = np.interp(pixels, grid, base)
    observed = np.interp(pixels, grid, moved)
    tau_model = -np.log(np.clip(model, 1e-6, None))
    usable = model > 0.02
    core = (np.abs(pixels - centre) < core_cm1) & usable & (tau_model > 0.1)
    if core.sum() < MIN_PIXELS:
        return np.nan, float(tau_model.max())
    near = (np.abs(pixels - centre) < shift_cm1) & usable
    shift = shift_and_scale(CubicSpline(pixels, model), pixels[near], observed[near])[0]
    return float(shift / DELTA_STEP), float(tau_model[core].max())


def atmosphere(profile_path, airmass, h2o_scale):
    from tellurix.io import load_atmosphere_csv

    profile = load_atmosphere_csv(ROOT / profile_path if not Path(profile_path).is_absolute() else profile_path)
    column = np.asarray(profile.air_column_cm2) * np.asarray(profile.vmr["H2O"]) * h2o_scale * airmass
    return {"pressure_bar": np.asarray(profile.line_pressure_bar("H2O"), float),
            "temperature_k": np.asarray(profile.line_temperature_k("H2O"), float),
            "slant_h2o_cm2": column}


def fit_pages(summary_path):
    """(v1, v2, airmass, profile, H2O log column scale) per fitted page, and the fit's settings."""
    summary = json.loads(Path(summary_path).read_text())
    pages = []
    for r in summary["results"]:
        params = r.get("parameters") or {}
        if "H2O" not in params or not r.get("airmass"):
            continue
        pages.append((float(r["v1"]), float(r["v2"]), float(r["airmass"]),
                      r.get("profile", summary["profile"]), float(params["H2O"])))
    return summary, pages


def table_effective_pressure(entry: dict, names) -> tuple[float, bool]:
    """A feature's P_eff over the named sets: the mean of the measured responses, or of
    the thin values where no set could measure one (a line too weak to saturate). And
    whether any set's response is off its thin value by over BLEND_LIMIT -- a feature in
    a stronger line's wing (with the neighbours removed it returns to the thin value:
    features 264 and 1082), whose measured offset is mostly the wing's, not its own."""
    present = [entry[n] for n in names if n in entry]
    measured = [x["response_atm"] for x in present if np.isfinite(x["response_atm"])]
    blended = any(abs(x["response_atm"] / x["thin_atm"] - 1.0) > BLEND_LIMIT
                  for x in present if np.isfinite(x["response_atm"]))
    values = measured or [x["thin_atm"] for x in present]
    return (float(np.mean(values)) if values else np.nan), blended


def summarize(report: dict, atm_check: Path | None) -> None:
    """The table's P_eff per feature, the air-shift error it implies, each echelle set's
    P_eff over the table's, and (``atm_check``) ATM's shift differences at each P_eff."""
    fts = [n for n, s in report["sets"].items() if s["kind"] == "fts"]
    features = report["features"]
    keys = sorted((k for k in features if any(n in features[k] for n in fts)), key=int)
    p_eff, blended = zip(*(table_effective_pressure(features[k], fts) for k in keys))
    p_eff, blended = np.array(p_eff), np.array(blended)
    nu = np.array([features[k]["nu"] for k in keys])
    offset = np.array([features[k]["offset_ms"] for k in keys])
    implied = offset / (C_MS / nu) / p_eff  # cm-1/atm
    for k, p, b, d in zip(keys, p_eff, blended, implied):
        features[k]["table"] = {"p_eff_atm": float(p), "blended": bool(b),
                                "implied_air_shift_error_cm1_per_atm": float(d)}
    clean = ~blended
    out = {"fts_sets": fts, "features": len(keys), "blended": int(blended.sum()),
           "p_eff_median_atm": float(np.median(p_eff[clean])),
           "p_eff_16_84": [float(x) for x in np.percentile(p_eff[clean], [16, 84])],
           "p_eff_by_e_lower": {}, "implied_air_shift_error": {
               "rms_cm1_per_atm": float(np.sqrt(np.mean(implied[clean] ** 2))),
               "median_abs_cm1_per_atm": float(np.median(np.abs(implied[clean]))),
               "abs_95_cm1_per_atm": float(np.percentile(np.abs(implied[clean]), 95)),
               "fraction_over_0p01": float(np.mean(np.abs(implied[clean]) > 0.01))}}
    e_lower = np.array([features[k]["e_lower_strongest"] for k in keys])
    for lo, hi in ((0, 300), (300, 1000), (1000, 1e9)):
        m = clean & (e_lower >= lo) & (e_lower < hi)
        out["p_eff_by_e_lower"][f"{lo:g}-{hi:g}"] = {"features": int(m.sum()),
                                                     "median_atm": float(np.median(p_eff[m]))}
    def thin_mean(entry, names, field):
        return float(np.mean([entry[n][field] for n in names if n in entry]))

    out["thin_pressure_median_atm"] = float(np.median([thin_mean(features[k], fts, "thin_pressure_atm")
                                                       for k in keys]))
    out["thin_temperature_median_k"] = float(np.median([thin_mean(features[k], fts, "thin_temperature_k")
                                                        for k in keys]))
    for name, s in report["sets"].items():
        if s["kind"] != "echelle":
            continue
        held = [(k, p) for k, p, b in zip(keys, p_eff, blended) if name in features[k] and not b
                and not table_effective_pressure(features[k], [name])[1]]
        ratio = np.array([table_effective_pressure(features[k], [name])[0] / p for k, p in held])
        # The same with the pure pressure: how much of the ratio is the 296/T factor.
        pressure = np.array([features[k][name]["thin_pressure_atm"] / thin_mean(features[k], fts, "thin_pressure_atm")
                             for k, _ in held])
        out[f"{name}_over_table"] = {"features": int(ratio.size), "median": float(np.median(ratio)),
                                     "p_16_84": [float(x) for x in np.percentile(ratio, [16, 84])],
                                     "pressure_only_median": float(np.median(pressure))}
    if atm_check is not None:
        per_feature = json.loads(Path(atm_check).read_text())["per_feature"]
        d = np.array([(per_feature.get(k) or {}).get("atm_minus_hitran2024_shift_ms_per_atm") or 0.0
                      for k in keys])
        m = clean & (d != 0.0)
        x, y = d[m] * p_eff[m], offset[m]
        out["atm"] = {"file": str(atm_check), "features": int(m.sum()),
                      "correlation": float(np.corrcoef(x, y)[0, 1]),
                      # 1 if ATM's shift differences, at each feature's P_eff, were the offsets.
                      "slope_offset_on_atm_prediction": float(x @ y / (x @ x)),
                      "inverse_slope": float(y @ y / (x @ y)),
                      "rms_offset_ms": float(np.sqrt(np.mean(y ** 2))),
                      "rms_prediction_ms": float(np.sqrt(np.mean(x ** 2))),
                      "rms_after_subtracting_prediction_ms": float(np.sqrt(np.mean((y - x) ** 2)))}
    report["table"] = out
    print("table", json.dumps(out, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--fit", action="append", default=[], metavar="NAME=SUMMARY_JSON")
    parser.add_argument("--echelle", action="append", default=[], metavar="NAME=SUMMARY_GLOB@R:PIXEL_KMS:CORE:SHIFT")
    parser.add_argument("--features", type=int, default=None, help="only the first N table features (a test)")
    parser.add_argument("--atm-check", type=Path, default=None,
                        help="scripts/compare_hitran2024_positions.py's JSON, run with --atm")
    parser.add_argument("--from-json", type=Path, default=None,
                        help="re-summarize an earlier output instead of computing")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.from_json:
        report = json.loads(args.from_json.read_text())
        summarize(report, args.atm_check)
        args.output.write_text(json.dumps(report, indent=1) + "\n")
        return

    from tellurix import AERLineDatabase
    from tellurix.download import DataPaths
    from tellurix_fts.line_depth import CORE_CM1, SHIFT_CM1, cluster_features, read_feature_lines

    paths = DataPaths.bootstrapped(ROOT)
    catalogue = read_feature_lines(paths.line_root)
    clusters = cluster_features(catalogue)
    with np.load(args.table) as data:
        table = dict(zip(data["feature"].tolist(), data["offset_ms"].tolist()))
        fits_of = dict(zip(data["feature"].tolist(), data["fits"].tolist())) if "fits" in data.files else {}
    features = sorted(table)[:args.features] if args.features else sorted(table)
    member_nu = np.concatenate([catalogue["nu"][clusters[k]["members"]] for k in features])
    lo, hi = member_nu.min() - 1.0, member_nu.max() + 1.0

    sets = []
    for item in args.fit:
        name, _, path = item.partition("=")
        summary, pages = fit_pages(ROOT / path)
        physics = summary["physics"]
        fwhm = float(physics["fwhm_cm1"])
        sets.append(dict(name=name, kind="fts", pages=pages, width_scale=float(physics["pressure_width_scale"]),
                         instrument={"fwhm_cm1": lambda nu, f=fwhm: f, "pixel_cm1": lambda nu, f=fwhm: f / 4.0},
                         core=CORE_CM1, shift=SHIFT_CM1))
    for item in args.echelle:
        name, _, rest = item.partition("=")
        pattern, _, spec = rest.partition("@")
        rp, pixel_kms, core, shift = (float(x) for x in spec.split(":"))
        pages, width = [], None
        for path in sorted(glob.glob(str(ROOT / pattern))):
            summary, p = fit_pages(path)
            pages += p
            width = float(summary["physics"]["pressure_width_scale"])
        sets.append(dict(name=name, kind="echelle", pages=pages, width_scale=width,
                         instrument={"fwhm_cm1": lambda nu, r=rp: nu / r,
                                     "pixel_cm1": lambda nu, v=pixel_kms: nu * v / 2.99792458e5},
                         core=core, shift=shift))

    databases = {}
    def database(width_scale):
        if width_scale not in databases:
            databases[width_scale] = AERLineDatabase(
                paths.line_file("H2O", 1), "H2O", (lo, hi), margin_cm1=1.0,
                pressure_shift_table=paths.pressure_shift_table("H2O", "hitran"),
                pressure_width_scale=width_scale, line_strength_table="step3_iter1")
        return databases[width_scale]

    report = {"generated_by": "scripts/feature_effective_pressure.py", "table": str(args.table),
              "delta_step_cm1_per_atm": DELTA_STEP, "sets": {s["name"]: {"kind": s["kind"]} for s in sets},
              "features": {}}
    for count, k in enumerate(features):
        cluster = clusters[k]
        if cluster["molecule"] != 1:
            continue
        entry = {"nu": cluster["nu"], "lines": cluster["lines"], "offset_ms": table[k],
                 "e_lower_strongest": cluster["e_lower_strongest"], "fits_in_table": fits_of.get(k)}
        for s in sets:
            hits = [p for p in s["pages"] if p[0] <= cluster["nu"] < p[1]]
            if not hits:
                continue
            db = database(s["width_scale"])
            nu_db = np.asarray(db.nu_lines)
            members = []
            for m in cluster["members"]:
                hit = np.where((np.abs(nu_db - catalogue["nu"][m]) < 5e-6)
                               & (np.asarray(db.isoid) == catalogue["isotope"][m]))[0]
                members += hit[:1].tolist()
            if not members:
                continue
            members = np.array(members)
            near = np.where(np.abs(nu_db - cluster["nu"]) < WINDOW_CM1 + 0.1)[0]
            neighbours = np.setdiff1d(near, members)
            # Every page holding the feature (an echelle set's groups; overlapping FTS
            # pages): the offset is a mean over them, and so is P_eff.
            thin, pressure, temperature, response, depth, airmass = [], [], [], [], [], []
            for page in hits:
                state = atmosphere(page[3], page[2], np.exp(page[4]))
                weighted = thin_weight(db, members, state)
                thin.append(weighted[0])
                pressure.append(weighted[1])
                temperature.append(weighted[2])
                r, d = measured_response(db, members, neighbours, cluster["nu"], state,
                                         s["instrument"], s["core"], s["shift"])
                response.append(r)
                depth.append(d)
                airmass.append(page[2])
            measured = [r for r in response if np.isfinite(r)]
            entry[s["name"]] = {"thin_atm": float(np.mean(thin)),
                                "thin_pressure_atm": float(np.mean(pressure)),
                                "thin_temperature_k": float(np.mean(temperature)),
                                "response_atm": float(np.mean(measured)) if measured else np.nan,
                                "pages": len(hits), "peak_tau": float(np.max(depth)),
                                "airmass": float(np.mean(airmass)),
                                "member_delta_air_spread": float(np.ptp(np.asarray(db.delta_air)[members]))}
        report["features"][str(k)] = entry
        if count % 100 == 0:
            print(f"{count}/{len(features)} feature {k} {json.dumps(entry)[:300]}", flush=True)

    # Per set and for the table: summary statistics.
    for s in sets:
        thin = np.array([f[s["name"]]["thin_atm"] for f in report["features"].values() if s["name"] in f])
        resp = np.array([f[s["name"]]["response_atm"] for f in report["features"].values() if s["name"] in f])
        ok = np.isfinite(resp)
        if not ok.any():
            continue
        report["sets"][s["name"]].update(
            features=int(thin.size), thin_median_atm=float(np.median(thin)),
            thin_16_84=[float(np.percentile(thin, 16)), float(np.percentile(thin, 84))],
            response_features=int(ok.sum()), response_median_atm=float(np.median(resp[ok])),
            response_16_84=[float(np.percentile(resp[ok], 16)), float(np.percentile(resp[ok], 84))],
            response_over_thin_median=float(np.median(resp[ok] / thin[ok])))
        print(s["name"], json.dumps(report["sets"][s["name"]]))
    summarize(report, args.atm_check)
    args.output.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
